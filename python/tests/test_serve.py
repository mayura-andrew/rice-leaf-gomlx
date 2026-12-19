"""HTTP contract of the Keras backend; mirrors go/cmd/serve/main_test.go so both
backends stay interchangeable behind the shared web/index.html."""

import io
import json

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("flask")

from conftest import REPO_ROOT
from rice_leaf.serve import BackendInfo, build_response, create_app

CLASSES = ["brown_spot", "healthy", "leaf_blast", "tungro"]
INFO = BackendInfo(backend="keras", framework="Keras", model="m", runtime="TF CPU", num_classes=4)
SIZE = 32


def png_bytes(w=48, h=40):
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[..., 0] = np.arange(w) * 4
    arr[..., 1] = 160
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def fixed(probs):
    def predict(img):
        assert img.shape == (SIZE, SIZE, 3) and img.dtype == np.float32
        assert img.min() >= 0.0 and img.max() <= 1.0
        return np.asarray(probs, dtype=np.float32)

    return predict


def client(predict, web_dir=REPO_ROOT / "web"):
    return create_app(CLASSES, predict, web_dir, INFO, img_size=SIZE).test_client()


def post_image(c, data, field="image"):
    return c.post(
        "/api/predict",
        data={field: (io.BytesIO(data), "leaf.png")},
        content_type="multipart/form-data",
    )


def test_build_response_matches_go():
    r = build_response(CLASSES, np.float32([0.1, 0.6, 0.25, 0.05]).tolist())
    assert r["predicted_class"] == "healthy" and r["is_healthy"] is True
    assert [p["class"] for p in r["top3"]] == ["healthy", "leaf_blast", "brown_spot"]
    assert r["confidence"] == float(np.float32(0.6))  # float32 -> float64, like Go
    assert len(build_response(["a", "b"], [0.3, 0.7])["top3"]) == 2


def test_predict_contract():
    res = post_image(client(fixed([0.7, 0.1, 0.15, 0.05])), png_bytes())
    assert res.status_code == 200
    assert res.headers["Content-Type"] == "application/json"
    body = json.loads(res.data)
    assert set(body) == {"predicted_class", "confidence", "is_healthy", "top3"}
    assert body["predicted_class"] == "brown_spot" and body["is_healthy"] is False
    assert [set(p) for p in body["top3"]] == [{"class", "confidence"}] * 3
    assert body["top3"][1]["class"] == "leaf_blast"


def failing(_img):
    raise RuntimeError("boom")


@pytest.mark.parametrize(
    ("method", "field", "data", "predict", "status", "message"),
    [
        ("GET", None, None, fixed([0.25] * 4), 405, "method not allowed"),
        ("POST", None, None, fixed([0.25] * 4), 400, "invalid multipart upload"),
        ("POST", "file", png_bytes(8, 8), fixed([0.25] * 4), 400, "missing image field"),
        ("POST", "image", b"not an image", fixed([0.25] * 4), 400, "unsupported or invalid image"),
        ("POST", "image", png_bytes(8, 8), failing, 500, "internal error"),
        ("POST", "image", png_bytes(8, 8), fixed([1.0]), 500, "internal error"),  # wrong #classes
    ],
)
def test_predict_errors(method, field, data, predict, status, message):
    c = client(predict)
    res = c.open("/api/predict", method=method) if data is None else post_image(c, data, field)
    assert res.status_code == status
    assert res.get_data(as_text=True) == message + "\n"  # same body as Go http.Error


def test_info():
    res = client(fixed([0.25] * 4)).get("/api/info")
    assert json.loads(res.data) == {
        "backend": "keras",
        "framework": "Keras",
        "model": "m",
        "runtime": "TF CPU",
        "num_classes": 4,
    }


def test_serves_shared_ui():
    res = client(fixed([0.25] * 4)).get("/")
    assert res.status_code == 200
    page = res.get_data(as_text=True)
    assert "/api/predict" in page and "/api/info" in page


def test_static_path_traversal_blocked(tmp_path):
    (tmp_path / "index.html").write_text("ui")
    res = client(fixed([0.25] * 4), web_dir=tmp_path).get("/../pyproject.toml")
    assert res.status_code == 404
