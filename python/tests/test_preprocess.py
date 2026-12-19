"""NumPy preprocessing port vs. the Go pipeline (go/internal/dataset)."""

import json

import numpy as np
import pytest
from PIL import Image

from conftest import REPO_ROOT
from rice_leaf.preprocess import (
    bilateral_filter,
    filter_with_quality_gate,
    letterbox_resize,
    load_rgb,
    preprocess_for_inference,
    psnr,
    ssim,
)

PARITY_DIR = REPO_ROOT / "testdata" / "parity"


def gradient(h, w):
    y, x = np.mgrid[0:h, 0:w]
    return np.stack([x * 255 / (w - 1), y * 255 / (h - 1), (x + y) % 16 * 16], -1).astype(
        np.float32
    )


@pytest.mark.skipif(not (PARITY_DIR / "expected.json").exists(), reason="parity fixture missing")
def test_matches_go_parity_fixture():
    """Same tensors as Go's PreprocessForInference (fixture written by Go)."""
    fx = json.loads((PARITY_DIR / "expected.json").read_text())
    retried = 0
    for case in fx["cases"]:
        path = PARITY_DIR / case["image"]
        size = fx["size"]
        gate = filter_with_quality_gate(letterbox_resize(load_rgb(path), size) * np.float32(255))
        assert gate.retried == case["retried"], case["image"]
        assert gate.ssim == pytest.approx(case["ssim"], abs=1e-9)
        assert gate.psnr == pytest.approx(case["psnr"], abs=1e-6)

        got = preprocess_for_inference(path, size).reshape(-1)
        want = np.asarray(case["values"], dtype=np.float32)
        assert got.dtype == np.float32
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-6, err_msg=case["image"])
        retried += case["retried"]
    assert retried == 1  # both gate branches covered


def test_letterbox_dimensions_and_padding():
    rgb = np.full((100, 200, 3), (255, 128, 0), dtype=np.uint8)
    out = letterbox_resize(rgb, 128)
    assert out.shape == (128, 128, 3) and out.dtype == np.float32
    assert out[0, 64].tolist() == [0, 0, 0]  # top bar
    np.testing.assert_allclose(out[64, 64], [1.0, 128 / 255, 0.0], atol=1e-6)


def test_letterbox_rounds_half_away_from_zero():
    # 128 * 3/8 = 48.0, 128 * 5/8... use a width that yields x.5: 256x85 -> 42.5 -> 43 rows.
    out = letterbox_resize(np.full((85, 256, 3), 200, dtype=np.uint8), 128)
    content_rows = int((out[:, 64, 0] > 0).sum())
    assert content_rows == 43  # Python round() would give 42


def test_ssim_psnr_identical():
    img = gradient(32, 32)
    assert ssim(img, img) == pytest.approx(1.0)
    assert psnr(img, img) == float("inf")
    assert ssim(img[:4, :4], img[:4, :4]) == 0.0  # smaller than one window


def test_bilateral_preserves_constant_image():
    img = np.full((16, 16, 3), 123.0, dtype=np.float32)
    np.testing.assert_allclose(bilateral_filter(img, 9, 75, 75), img, atol=1e-4)


def test_preprocess_accepts_bytes_and_pil(tmp_path):
    img = Image.fromarray(gradient(30, 40).astype(np.uint8))
    p = tmp_path / "x.png"
    img.save(p)
    a = preprocess_for_inference(p, 32)
    b = preprocess_for_inference(p.read_bytes(), 32)
    c = preprocess_for_inference(img, 32)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, c)
    assert a.shape == (32, 32, 3) and a.min() >= 0 and a.max() <= 1


def test_load_rgb_rejects_garbage():
    with pytest.raises(ValueError):
        load_rgb(b"not an image")
