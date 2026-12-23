#!/usr/bin/env python3
"""Make the report figure of before/after preprocessing samples.

go/cmd/prepare saves one side-by-side PNG per class in data/samples/
(left: 128x128 letterbox-resized image, right: after the bilateral filter
and SSIM gate). This script arranges all 10 into one figure: each class is a
column with the resized image on top and the filtered image below, in two
bands of five classes. It writes a PDF for LaTeX and a 300 dpi PNG preview:

    python scripts/make_samples_figure.py      # report/preprocessing_samples.{pdf,png}

Pixels are enlarged with nearest-neighbour scaling, so the figure shows the
true 128x128 model inputs without extra smoothing.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

FIG_WIDTH_IN = 12.2 / 2.54  # LNCS text width
SCALE = 4  # 128 px -> 512 px, nearest neighbour


def pretty(name: str) -> str:
    return name.replace("_", " ").capitalize()


def halves(path: Path) -> tuple[Image.Image, Image.Image]:
    """Split a side-by-side sample into (resized, filtered), enlarged."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    left, right = img.crop((0, 0, w // 2, h)), img.crop((w // 2, 0, w, h))
    size = (w // 2 * SCALE, h * SCALE)
    return left.resize(size, Image.Resampling.NEAREST), right.resize(size, Image.Resampling.NEAREST)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", type=Path, default=Path("data/samples"))
    p.add_argument("--classes", type=Path, default=Path("data/splits/classes.json"))
    p.add_argument("--out", type=Path, default=Path("report/preprocessing_samples"),
                   help="output path without extension (.pdf and .png are written)")
    args = p.parse_args()

    idx_to_name = json.loads(args.classes.read_text())
    classes = [idx_to_name[k] for k in sorted(idx_to_name, key=int)]
    paths = [args.samples / f"{c}_comparison.png" for c in classes]
    missing = [str(x) for x in paths if not x.is_file()]
    if missing:
        raise SystemExit("missing samples (run go/cmd/prepare first): " + ", ".join(missing))

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10", "CMU Serif", "Times New Roman", "DejaVu Serif"],
        "axes.formatter.use_mathtext": True,
        "font.size": 8,
        "pdf.fonttype": 42,
    })
    cols = 5
    # rows: resized, filtered, label gap, resized, filtered (images are square)
    ratios = [1, 1, 0.42, 1, 1]
    fig = plt.figure(figsize=(FIG_WIDTH_IN, FIG_WIDTH_IN * sum(ratios) / cols * 1.02))
    gs = fig.add_gridspec(len(ratios), cols, height_ratios=ratios, wspace=0.04, hspace=0.04,
                          left=0.045, right=0.995, top=0.995, bottom=0.075)
    image_rows = [(0, 1), (3, 4)]
    for k, (c, path) in enumerate(zip(classes, paths)):
        band, col = divmod(k, cols)
        before, after = halves(path)
        top = fig.add_subplot(gs[image_rows[band][0], col])
        bottom = fig.add_subplot(gs[image_rows[band][1], col])
        top.imshow(before, interpolation="nearest")
        bottom.imshow(after, interpolation="nearest")
        for ax in (top, bottom):
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.4)
                sp.set_color("#8B919B")
        label = textwrap.fill(f"({chr(ord('a') + k)}) {pretty(c)}", width=17)
        bottom.text(0.5, -0.05, label, transform=bottom.transAxes, ha="center", va="top",
                    fontsize=8, linespacing=1.1)
        if col == 0:
            top.set_ylabel("Resized", fontsize=8)
            bottom.set_ylabel("Filtered", fontsize=8)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext, kw in ((".pdf", {}), (".png", {"dpi": 300})):
        fig.savefig(args.out.with_suffix(ext), bbox_inches="tight", pad_inches=0.02, **kw)
    print(f"Wrote {args.out.with_suffix('.pdf')} and {args.out.with_suffix('.png')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
