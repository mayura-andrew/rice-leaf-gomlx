"""NumPy port of the Go preprocessing pipeline (``go/internal/dataset``).

Used for inference on raw photos (``--predict`` and the web server) so the
Keras backend sees exactly what ``go/cmd/prepare`` produced for training:

    letterbox resize to 128x128 (align-corners bilinear, zero padding)
    -> bilateral filter (d=9, sigma 75/75) on the [0, 255] scale
    -> if SSIM < 0.85, re-filter with sigma 35/35
    -> divide by 255 -> float32 in [0, 1]

Every step mirrors the Go code operation-for-operation (including float32 vs
float64 precision and Go's round-half-away-from-zero). The shared fixture in
``testdata/parity/`` is checked by both test suites.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from rice_leaf.config import IMG_SIZE

# Mirrors go/internal/dataset/preprocess.go.
BILATERAL_DIAMETER = 9
SIGMA_COLOR = 75.0
SIGMA_SPACE = 75.0
FALLBACK_SIGMA = 35.0
MIN_SSIM = 0.85
SSIM_WINDOW = 8

ImageSource = str | Path | bytes | Image.Image


@dataclass(frozen=True)
class GateResult:
    """Outcome of :func:`filter_with_quality_gate` (mirrors Go ``GateResult``)."""

    filtered: np.ndarray  # float32 [H, W, 3] on the [0, 255] scale
    ssim: float
    psnr: float  # dB; +inf if identical
    retried: bool


def load_rgb(source: ImageSource) -> np.ndarray:
    """Decode an image (path, raw bytes or PIL image) to uint8 ``[H, W, 3]``.

    Raises ``ValueError`` if the data is not a decodable image.
    """
    try:
        if isinstance(source, Image.Image):
            img = source
        elif isinstance(source, bytes):
            img = Image.open(io.BytesIO(source))
        else:
            img = Image.open(source)
        return np.asarray(img.convert("RGB"), dtype=np.uint8)
    except (OSError, SyntaxError, Image.DecompressionBombError) as e:
        raise ValueError(f"unsupported or invalid image: {e}") from e


def _go_round(x: float) -> int:
    """Go's ``math.Round`` for non-negative x (half away from zero)."""
    return int(np.floor(x + 0.5))


def letterbox_resize(rgb: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Port of Go ``dataset.LoadImageNHWC`` after decoding.

    Aspect-preserving align-corners bilinear resize, centred on a zero
    canvas. Returns float32 ``[size, size, 3]`` in ``[0, 1]``.
    """
    src_h, src_w = rgb.shape[:2]
    # Go: float32(v * 257) * float32(1/65535), i.e. 16-bit RGBA() scaled to [0, 1].
    inv = np.float32(1.0 / 65535.0)
    src = rgb.astype(np.float32) * np.float32(257.0) * inv

    scale = min(size / src_w, size / src_h)
    new_w = max(1, _go_round(src_w * scale))
    new_h = max(1, _go_round(src_h * scale))
    pad_x = (size - new_w) // 2
    pad_y = (size - new_h) // 2

    sy = np.arange(new_h, dtype=np.float64) * (src_h - 1) / max(new_h - 1, 1)
    sx = np.arange(new_w, dtype=np.float64) * (src_w - 1) / max(new_w - 1, 1)
    y0 = np.floor(sy).astype(np.int64)
    x0 = np.floor(sx).astype(np.int64)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    fy = (sy - y0).astype(np.float32)[:, None, None]
    fx = (sx - x0).astype(np.float32)[None, :, None]

    v00 = src[y0][:, x0]
    v10 = src[y0][:, x1]
    v01 = src[y1][:, x0]
    v11 = src[y1][:, x1]
    one = np.float32(1.0)
    top = v00 * (one - fx) + v10 * fx
    bot = v01 * (one - fx) + v11 * fx

    out = np.zeros((size, size, 3), dtype=np.float32)
    out[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = top * (one - fy) + bot * fy
    return out


def bilateral_filter(
    src: np.ndarray, diameter: int, sigma_color: float, sigma_space: float
) -> np.ndarray:
    """Port of Go ``dataset.BilateralFilter`` for ``[H, W, C]`` float arrays.

    Square window; neighbours outside the image are skipped (no padding
    values contribute). Accumulates in float64, returns float32.
    """
    h, w = src.shape[:2]
    r = diameter // 2
    x = src.astype(np.float64)
    padded = np.pad(x, ((r, r), (r, r), (0, 0)))
    valid = np.pad(np.ones((h, w, 1)), ((r, r), (r, r), (0, 0)))
    two_space_sq = 2.0 * sigma_space * sigma_space
    two_color_sq = 2.0 * sigma_color * sigma_color

    sum_w = np.zeros_like(x)
    sum_v = np.zeros_like(x)
    # Same dy-outer / dx-inner order as the Go loops.
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            space_w = np.exp(-float(dx * dx + dy * dy) / two_space_sq)
            nb = padded[r + dy : r + dy + h, r + dx : r + dx + w]
            ok = valid[r + dy : r + dy + h, r + dx : r + dx + w]
            diff = nb - x
            wgt = space_w * np.exp(-(diff * diff) / two_color_sq) * ok
            sum_w += wgt
            sum_v += wgt * nb
    return (sum_v / sum_w).astype(np.float32)


def ssim(orig: np.ndarray, proc: np.ndarray, max_val: float = 255.0) -> float:
    """Port of Go ``dataset.SSIM``: mean SSIM over non-overlapping 8x8 windows
    per channel (partial edge windows are ignored). Returns 0 if none fit."""
    h, w, c = orig.shape
    bh, bw = h // SSIM_WINDOW, w // SSIM_WINDOW
    if bh == 0 or bw == 0:
        return 0.0
    win = SSIM_WINDOW

    def blocks(a: np.ndarray) -> np.ndarray:
        a = a[: bh * win, : bw * win].astype(np.float64)
        return a.reshape(bh, win, bw, win, c).transpose(0, 2, 4, 1, 3).reshape(bh, bw, c, -1)

    bx, by = blocks(orig), blocks(proc)
    mu_x, mu_y = bx.mean(-1), by.mean(-1)
    dx, dy = bx - mu_x[..., None], by - mu_y[..., None]
    var_x, var_y = (dx * dx).mean(-1), (dy * dy).mean(-1)
    cov = (dx * dy).mean(-1)
    c1, c2 = (0.01 * max_val) ** 2, (0.03 * max_val) ** 2
    num = (2 * mu_x * mu_y + c1) * (2 * cov + c2)
    den = (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)
    return float((num / den).mean())


def psnr(orig: np.ndarray, proc: np.ndarray, max_val: float = 255.0) -> float:
    """Port of Go ``dataset.PSNR`` in dB (+inf for identical inputs)."""
    mse = float(np.mean((orig.astype(np.float64) - proc.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10.0 * np.log10(max_val * max_val / mse)


def filter_with_quality_gate(raw255: np.ndarray) -> GateResult:
    """Port of Go ``dataset.FilterWithQualityGate``."""
    filtered = bilateral_filter(raw255, BILATERAL_DIAMETER, SIGMA_COLOR, SIGMA_SPACE)
    score = ssim(raw255, filtered)
    retried = False
    if score < MIN_SSIM:
        retried = True
        filtered = bilateral_filter(raw255, BILATERAL_DIAMETER, FALLBACK_SIGMA, FALLBACK_SIGMA)
        score = ssim(raw255, filtered)
    return GateResult(filtered=filtered, ssim=score, psnr=psnr(raw255, filtered), retried=retried)


def preprocess_for_inference(source: ImageSource, size: int = IMG_SIZE) -> np.ndarray:
    """Full raw-photo pipeline (Go ``dataset.PreprocessForInference``).

    Returns float32 ``[size, size, 3]`` in ``[0, 1]``.
    """
    img01 = letterbox_resize(load_rgb(source), size)
    filtered = filter_with_quality_gate(img01 * np.float32(255.0)).filtered
    return filtered / np.float32(255.0)
