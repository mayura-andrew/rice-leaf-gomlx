#!/usr/bin/env python3
"""Make the report figure showing one example photograph per class.

Builds a 2 x 5 grid of the 10 rice leaf classes from the raw field photos in
data/raw/rice_data_set, labelled (a)-(j), and writes a vector PDF (for
LaTeX) plus a 300 dpi PNG preview:

    python scripts/make_class_figure.py                 # report/class_examples.{pdf,png}
    python scripts/make_class_figure.py --pick tungro=tungro12.jpg

By default it uses hand-picked originals (CURATED below) that show the
symptom clearly. Many files in the dataset are augmented copies whose
borders are smeared by edge-replication fill, which looks wrong in print.
--random picks with a fixed seed instead; --pick CLASS=FILENAME overrides
one class. Each photo is centre-cropped to a square so the tiles line up.
"""

from __future__ import annotations

import argparse
import json
import random
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
# Clean, representative originals (no augmentation artefacts), one per class.
CURATED = {
    "bacterial_leaf_blight": "bacterial_leaf_blight19.jpg",
    "brown_spot": "IMG_20231014_173242.jpg",
    "healthy": "healthy74.jpg",
    "leaf_blast": "leaf_blast995.jpg",
    "leaf_scald": "leaf_scald990.jpg",
    "narrow_brown_spot": "narrow_brown_spot677.jpg",
    "neck_blast": "neck_blast408.jpg",
    "rice_hispa": "rice_hispa36.jpg",
    "sheath_blight": "sheath_blight819.jpg",
    "tungro": "TUNGRO1_082.jpg",
}
# LNCS text width is 12.2 cm.
FIG_WIDTH_IN = 12.2 / 2.54


def pretty(name: str) -> str:
    """bacterial_leaf_blight -> Bacterial leaf blight"""
    return name.replace("_", " ").capitalize()


def class_dirs(raw_root: Path, classes: list[str]) -> dict[str, Path]:
    """Map class names to raw folders, ignoring case (the dataset has 'Healthy')."""
    by_lower = {d.name.lower(): d for d in raw_root.iterdir() if d.is_dir()}
    missing = [c for c in classes if c.lower() not in by_lower]
    if missing:
        raise SystemExit(f"no raw folder for: {', '.join(missing)} under {raw_root}")
    return {c: by_lower[c.lower()] for c in classes}


def square(img: Image.Image, size: int) -> Image.Image:
    """Centre-crop to a square and resize."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    return ImageOps.fit(img, (size, size), method=Image.Resampling.LANCZOS)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=Path("data/raw/rice_data_set"))
    p.add_argument("--classes", type=Path, default=Path("data/splits/classes.json"))
    p.add_argument("--out", type=Path, default=Path("report/class_examples"),
                   help="output path without extension (.pdf and .png are written)")
    p.add_argument("--random", action="store_true", help="pick seeded random examples instead of CURATED")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pick", action="append", default=[], metavar="CLASS=FILE",
                   help="use this file for a class (repeatable)")
    p.add_argument("--tile", type=int, default=600, help="pixels per tile side")
    args = p.parse_args()

    idx_to_name = json.loads(args.classes.read_text())
    classes = [idx_to_name[k] for k in sorted(idx_to_name, key=int)]
    dirs = class_dirs(args.raw, classes)
    picks = dict(s.split("=", 1) for s in args.pick)
    unknown = set(picks) - set(classes)
    if unknown:
        raise SystemExit(f"--pick: unknown class {', '.join(sorted(unknown))}")

    rng = random.Random(args.seed)
    chosen: dict[str, Path] = {}
    for c in classes:
        files = sorted(f for f in dirs[c].iterdir() if f.suffix.lower() in IMAGE_EXTS)
        if c in picks:
            chosen[c] = dirs[c] / picks[c]
        elif not args.random and c in CURATED:
            chosen[c] = dirs[c] / CURATED[c]
        else:
            chosen[c] = rng.choice(files)
        if not chosen[c].is_file():
            raise SystemExit(f"not found: {chosen[c]}")

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10", "CMU Serif", "Times New Roman", "DejaVu Serif"],
        "font.size": 8,
        "pdf.fonttype": 42,  # embed TrueType so text stays selectable in the PDF
    })
    rows, cols = 2, 5
    fig, axes = plt.subplots(rows, cols, figsize=(FIG_WIDTH_IN, FIG_WIDTH_IN * 0.56))
    for k, (ax, c) in enumerate(zip(axes.flat, classes)):
        ax.imshow(square(Image.open(chosen[c]), args.tile))
        ax.set_axis_off()
        # Wrap long names so neighbouring labels never touch.
        label = textwrap.fill(f"({chr(ord('a') + k)}) {pretty(c)}", width=17)
        ax.text(0.5, -0.04, label, transform=ax.transAxes, ha="center", va="top",
                fontsize=8, linespacing=1.1)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.1, wspace=0.05, hspace=0.32)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext, kw in ((".pdf", {}), (".png", {"dpi": 300})):
        fig.savefig(args.out.with_suffix(ext), bbox_inches="tight", pad_inches=0.02, **kw)
    print("Examples used:")
    for k, c in enumerate(classes):
        print(f"  ({chr(ord('a') + k)}) {c:22s} {chosen[c]}")
    print(f"Wrote {args.out.with_suffix('.pdf')} and {args.out.with_suffix('.png')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
