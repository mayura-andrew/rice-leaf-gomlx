"""Keras web backend serving the shared UI in ``web/``.

A drop-in alternative to Go's ``go/cmd/serve``: it serves the same
``web/index.html`` and implements the same HTTP contract, so the page works
unchanged against either backend.

    GET  /              static UI (files from --web-dir)
    GET  /api/info      {"backend", "framework", "model", "runtime", "num_classes"}
    POST /api/predict   multipart field "image" ->
                        {"predicted_class", "confidence", "is_healthy", "top3": [...]}

Raw uploads go through :mod:`rice_leaf.preprocess`, a bit-exact port of the Go
pipeline, so both backends feed identical tensors to their models.

Run from the repository root::

    python python/serve_keras.py                # http://localhost:8081
    python python/serve_keras.py --port 9000 --host 127.0.0.1
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from flask import Flask, Response, request, send_from_directory

from rice_leaf.config import HEALTHY_CLASS, IMG_SIZE, TrainConfig
from rice_leaf.preprocess import preprocess_for_inference

log = logging.getLogger("rice_leaf.serve")

# Maps a [size, size, 3] float32 image in [0, 1] to per-class probabilities.
PredictFn = Callable[[np.ndarray], np.ndarray]

MAX_UPLOAD_BYTES = 32 << 20


@dataclass(frozen=True)
class BackendInfo:
    """Payload of ``GET /api/info``; lets the shared UI label the backend."""

    backend: str
    framework: str
    model: str
    runtime: str
    num_classes: int


def build_response(classes: Sequence[str], probs: Sequence[float]) -> dict[str, Any]:
    """Rank probabilities into the ``/api/predict`` payload (mirrors Go ``buildResponse``)."""
    preds = [{"class": c, "confidence": float(p)} for c, p in zip(classes, probs, strict=True)]
    preds.sort(key=lambda d: d["confidence"], reverse=True)  # stable, like sort.SliceStable
    best = preds[0]
    return {
        "predicted_class": best["class"],
        "confidence": best["confidence"],
        "is_healthy": best["class"] == HEALTHY_CLASS,
        "top3": preds[:3],
    }


def _text(body: str, status: int) -> Response:
    # Same shape as Go's http.Error: plain text with a trailing newline.
    return Response(body + "\n", status=status, mimetype="text/plain")


def _json(payload: dict[str, Any]) -> Response:
    # Compact UTF-8 JSON + newline: byte-compatible with Go's json.Encoder.
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    return Response(body + "\n", mimetype="application/json")


def create_app(
    classes: Sequence[str],
    predict: PredictFn,
    web_dir: Path,
    info: BackendInfo,
    img_size: int = IMG_SIZE,
) -> Flask:
    """Build the Flask app. ``predict`` is injected so tests can use a fake."""
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES
    web_root = str(web_dir.resolve())

    @app.get("/")
    def index() -> Response:
        return send_from_directory(web_root, "index.html")

    @app.get("/<path:filename>")
    def static_files(filename: str) -> Response:
        return send_from_directory(web_root, filename)

    @app.get("/api/info")
    def api_info() -> Response:
        return _json(asdict(info))

    @app.route("/api/predict", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    def api_predict() -> Response:
        if request.method != "POST":
            return _text("method not allowed", 405)
        if request.mimetype != "multipart/form-data":
            return _text("invalid multipart upload", 400)
        upload = request.files.get("image")
        if upload is None:
            return _text("missing image field", 400)

        try:
            img = preprocess_for_inference(upload.read(), img_size)
        except ValueError:
            return _text("unsupported or invalid image", 400)

        try:
            probs = np.asarray(predict(img), dtype=np.float32).reshape(-1)
        except Exception:
            log.exception("predict failed")
            return _text("internal error", 500)
        if probs.size != len(classes):
            log.error("got %d probabilities for %d classes", probs.size, len(classes))
            return _text("internal error", 500)

        return _json(build_response(classes, probs.tolist()))

    return app


class KerasPredictor:
    """Thread-safe softmax inference with a saved Keras model."""

    def __init__(self, model_path: Path) -> None:
        import tensorflow as tf

        from rice_leaf.model import load_saved_model

        self._tf = tf
        self._model = load_saved_model(model_path)
        self._lock = threading.Lock()
        gpus = tf.config.list_logical_devices("GPU")
        self.runtime = f"TensorFlow {tf.__version__} · {'GPU' if gpus else 'CPU'}"

    def __call__(self, img: np.ndarray) -> np.ndarray:
        batch = img[np.newaxis, ...]
        with self._lock:
            logits = self._model(batch, training=False)
        return self._tf.nn.softmax(logits, axis=-1).numpy()[0]


def build_parser() -> argparse.ArgumentParser:
    defaults = TrainConfig()
    p = argparse.ArgumentParser(
        prog="serve_keras.py",
        description="Serve the shared web UI backed by the Keras rice_cnn_v2 model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--host", default="0.0.0.0", help="interface to bind (0.0.0.0 = all, like Go :8080)"
    )
    p.add_argument("--port", type=int, default=8081, help="port (Go go/cmd/serve defaults to 8080)")
    p.add_argument("--model", type=Path, default=defaults.model_out, help="saved .keras model")
    p.add_argument("--classes", type=Path, default=defaults.classes_json, help="class index map")
    p.add_argument("--web-dir", type=Path, default=Path("web"), help="static UI directory")
    p.add_argument("--threads", type=int, default=4, help="server worker threads")
    p.add_argument("--gpu", action="store_true", help="allow GPU use (default: CPU only)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    for path, what in ((args.model, "model"), (args.classes, "class map")):
        if not path.is_file():
            print(f"error: {what} not found: {path}", file=sys.stderr)
            return 1
    if not (args.web_dir / "index.html").is_file():
        print(
            f"error: {args.web_dir}/index.html not found (run from the repo root)", file=sys.stderr
        )
        return 1

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    if not args.gpu:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

    from waitress import serve

    from rice_leaf.data import load_class_names

    classes = load_class_names(args.classes)
    predictor = KerasPredictor(args.model)
    info = BackendInfo(
        backend="keras",
        framework="Keras",
        model=args.model.stem,
        runtime=predictor.runtime,
        num_classes=len(classes),
    )
    app = create_app(classes, predictor, args.web_dir, info)

    shown = "localhost" if args.host in ("0.0.0.0", "::") else args.host
    print(f"Rice Leaf Disease Classifier UI (Keras) running at http://{shown}:{args.port}")
    serve(app, host=args.host, port=args.port, threads=args.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
