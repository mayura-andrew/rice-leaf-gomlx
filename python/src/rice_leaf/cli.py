"""Command-line entry point: train, evaluate or predict with Keras rice_cnn_v2.

Examples (from the repository root)::

    python python/train_keras.py                       # train + evaluate
    python python/train_keras.py --eval-only           # evaluate saved model
    python python/train_keras.py --predict leaf.jpg    # single-image inference
    python python/train_keras.py --norm layer          # v3 LayerNorm ablation

``--norm layer|rms`` defaults ``--model-out`` to ``checkpoints/keras_cnn_v3_<norm>.keras``
and ``--report-dir`` to ``report/v3_<norm>``, so the v2 BatchNorm model and its
reports are never overwritten.

TensorFlow is imported only after the device has been configured, so ``--help``
is instant and ``CUDA_VISIBLE_DEVICES`` takes effect.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from rice_leaf.config import (
    DEFAULT_NORM,
    HEALTHY_CLASS,
    NORMS,
    SEED,
    TrainConfig,
    default_model_out,
    default_report_dir,
)


def build_parser() -> argparse.ArgumentParser:
    defaults = TrainConfig()
    p = argparse.ArgumentParser(
        prog="train_keras.py",
        description="Train/evaluate Keras rice_cnn_v2 on the GoMLX data splits.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--splits-dir",
        type=Path,
        default=defaults.splits_dir,
        help="directory with train/val/test.csv and classes.json",
    )
    p.add_argument("--epochs", type=int, default=defaults.epochs, help="training epochs")
    p.add_argument("--batch-size", type=int, default=defaults.batch_size, help="mini-batch size")
    p.add_argument("--lr", type=float, default=defaults.learning_rate, help="Adam learning rate")
    p.add_argument("--seed", type=int, default=SEED, help="global RNG seed")
    p.add_argument(
        "--norm",
        choices=NORMS,
        default=DEFAULT_NORM,
        help="normalization after each conv: batch (v2), layer or rms (v3 ablation)",
    )
    p.add_argument(
        "--model-out",
        type=Path,
        default=None,
        help="best-validation model path, read by --eval-only / --predict "
        f"(default {defaults.model_out}, or checkpoints/keras_cnn_v3_<norm>.keras)",
    )
    p.add_argument(
        "--report-dir",
        type=Path,
        default=None,
        help="output directory for keras_* CSVs and figures "
        f"(default {defaults.report_dir}/, or report/v3_<norm>/)",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--predict",
        type=Path,
        default=None,
        metavar="IMAGE",
        help="run inference on a single leaf image and exit",
    )
    mode.add_argument(
        "--eval-only",
        action="store_true",
        help="skip training; evaluate --model-out on the test split",
    )
    p.add_argument(
        "--overwrite", action="store_true", help="allow training to replace an existing --model-out"
    )
    p.add_argument(
        "--gpu",
        action="store_true",
        help="allow GPU use; otherwise CUDA_VISIBLE_DEVICES=-1 forces CPU",
    )
    return p


def configure_runtime(use_gpu: bool) -> None:
    """Set TF environment defaults. Must run before TensorFlow is imported.

    Values already present in the environment are respected.
    """
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    if not use_gpu:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")


def _evaluate_and_report(model_path: Path, cfg: TrainConfig, class_names: list[str]) -> None:
    import numpy as np

    from rice_leaf.data import load_split_csv, make_dataset
    from rice_leaf.metrics import evaluate_predictions, plot_confusion_matrix, save_confusion_csv
    from rice_leaf.model import load_saved_model

    test = load_split_csv(cfg.split_csv("test"), class_names)
    model = load_saved_model(model_path)
    logits = model.predict(make_dataset(test, cfg.batch_size), verbose=0)
    result = evaluate_predictions(test.labels, np.argmax(logits, axis=1), class_names)

    print("\n=== Held-Out Test Set Classification Report ===")
    print(result.report)
    print(result.summary(len(test)))

    save_confusion_csv(result.confusion, class_names, cfg.report_dir / "keras_confusion_matrix.csv")
    plot_confusion_matrix(
        result.confusion, class_names, cfg.report_dir / "keras_confusion_matrix.png"
    )


def train(cfg: TrainConfig, class_names: list[str], norm: str = DEFAULT_NORM) -> None:
    import tensorflow as tf

    from rice_leaf.data import load_split_csv, make_dataset
    from rice_leaf.metrics import plot_learning_curves, save_history_csv
    from rice_leaf.model import build_rice_cnn_v2, compile_model

    train_split = load_split_csv(cfg.split_csv("train"), class_names)
    val_split = load_split_csv(cfg.split_csv("val"), class_names)
    print(
        f"Loaded splits: {len(train_split)} train / {len(val_split)} val "
        f"({len(class_names)} classes)"
    )

    model = compile_model(
        build_rice_cnn_v2(num_classes=len(class_names), norm=norm), cfg.learning_rate
    )
    model.summary()

    cfg.model_out.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(cfg.model_out), monitor="val_loss", save_best_only=True, verbose=1
    )

    t0 = time.perf_counter()
    hist = model.fit(
        make_dataset(train_split, cfg.batch_size, shuffle=True, seed=cfg.seed),
        validation_data=make_dataset(val_split, cfg.batch_size),
        epochs=cfg.epochs,
        callbacks=[checkpoint],
    )
    minutes = (time.perf_counter() - t0) / 60.0
    print(f"\nTraining finished in {minutes:.2f} min. Best model saved to {cfg.model_out}")

    save_history_csv(hist.history, cfg.report_dir / "keras_training_history.csv")
    plot_learning_curves(hist.history, cfg.report_dir / "keras_learning_curves.png")


def predict(model_path: Path, image_path: Path, class_names: list[str]) -> None:
    import numpy as np
    import tensorflow as tf

    from rice_leaf.model import load_saved_model
    from rice_leaf.preprocess import preprocess_for_inference

    model = load_saved_model(model_path)
    # Raw photo -> same letterbox + bilateral/SSIM pipeline as Go go/cmd/serve.
    batch = preprocess_for_inference(image_path)[np.newaxis, ...]

    t0 = time.perf_counter()
    probs = tf.nn.softmax(model(batch, training=False), axis=-1).numpy()[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    top3 = np.argsort(probs)[::-1][:3]
    best = int(top3[0])
    print(f"\nImage      : {image_path}")
    print(f"Prediction : {class_names[best]} ({probs[best] * 100:.2f}%)")
    print(f"Is Healthy : {class_names[best].lower() == HEALTHY_CLASS}")
    print(f"Latency    : {elapsed_ms:.1f} ms")
    print("Top-3:")
    for rank, idx in enumerate(top3, start=1):
        print(f"  {rank}. {class_names[idx]:22s} {probs[idx] * 100:6.2f}%")


def resolve_config(args: argparse.Namespace) -> TrainConfig:
    """Build the run config, filling --model-out / --report-dir from --norm."""
    return TrainConfig(
        splits_dir=args.splits_dir,
        model_out=args.model_out or default_model_out(args.norm),
        report_dir=args.report_dir or default_report_dir(args.norm),
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cfg = resolve_config(args)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    needs_model = args.predict is not None or args.eval_only
    if needs_model and not cfg.model_out.is_file():
        print(f"error: model not found: {cfg.model_out}", file=sys.stderr)
        return 1
    if not needs_model and cfg.model_out.exists() and not args.overwrite:
        print(
            f"error: {cfg.model_out} already exists; pass --overwrite to replace it "
            "or choose another --model-out",
            file=sys.stderr,
        )
        return 1

    configure_runtime(args.gpu)

    from rice_leaf.data import load_class_names
    from rice_leaf.model import set_seeds

    set_seeds(cfg.seed)
    class_names = load_class_names(cfg.classes_json)

    if args.predict is not None:
        predict(cfg.model_out, args.predict, class_names)
        return 0
    if not args.eval_only:
        train(cfg, class_names, norm=args.norm)
    # Evaluate the best-validation checkpoint for an unbiased test score.
    _evaluate_and_report(cfg.model_out, cfg, class_names)
    print(f"Saved Keras metrics & monochrome LNCS figures under {cfg.report_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
