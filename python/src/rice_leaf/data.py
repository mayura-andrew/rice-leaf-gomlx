"""Readers for the split manifests produced by Go ``go/cmd/prepare`` and the
corresponding ``tf.data`` input pipelines.

The CSV / JSON readers are pure Python; TensorFlow is imported lazily so they
can be used (and tested) without paying the TensorFlow start-up cost.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rice_leaf.config import CHANNELS, IMG_SIZE, SEED

if TYPE_CHECKING:
    import tensorflow as tf

# Accepted column names (case/whitespace-insensitive), in priority order.
PATH_COLUMNS = ("path", "filepath", "file_path", "image_path", "image", "file", "filename")
LABEL_COLUMNS = ("label_id", "label", "class_id", "target", "class_name", "class")


@dataclass(frozen=True)
class Split:
    """One split manifest: image paths and integer labels of equal length."""

    paths: list[str]
    labels: list[int]

    def __len__(self) -> int:
        return len(self.paths)


def load_class_names(classes_json: Path) -> list[str]:
    """Return class names ordered by label id.

    Supported formats:
        * ``{"0": "bacterial_leaf_blight", "1": "brown_spot", ...}`` (Go ``go/cmd/prepare``)
        * ``["bacterial_leaf_blight", "brown_spot", ...]``
        * ``{"classes": ["bacterial_leaf_blight", ...]}``
    """
    with classes_json.open(encoding="utf-8") as f:
        data: Any = json.load(f)

    if isinstance(data, dict) and isinstance(data.get("classes"), list):
        data = data["classes"]
    if isinstance(data, list):
        names = [str(x) for x in data]
    elif isinstance(data, dict):
        try:
            by_id = {int(k): str(v) for k, v in data.items()}
        except ValueError as e:
            raise ValueError(f"{classes_json}: keys must be integer label ids") from e
        missing = sorted(set(range(len(by_id))) - by_id.keys())
        if missing:
            raise ValueError(
                f"{classes_json}: label ids must be 0..{len(by_id) - 1}, missing {missing}"
            )
        names = [by_id[i] for i in range(len(by_id))]
    else:
        raise ValueError(f"{classes_json}: unsupported classes.json format ({type(data).__name__})")

    if not names:
        raise ValueError(f"{classes_json}: no classes defined")
    if len(set(names)) != len(names):
        raise ValueError(f"{classes_json}: duplicate class names")
    return names


def _pick_column(fieldnames: Sequence[str], candidates: Sequence[str], fallback: int) -> str:
    normalized = {name.strip().lower(): name for name in fieldnames}
    for cand in candidates:
        if cand in normalized:
            return normalized[cand]
    if len(fieldnames) <= fallback:
        raise ValueError(
            f"cannot find a column among {list(candidates)} in header {list(fieldnames)}"
        )
    return fieldnames[fallback]


def load_split_csv(csv_path: Path, class_names: Sequence[str], root: Path | None = None) -> Split:
    """Read a ``data/splits/{train,val,test}.csv`` manifest.

    The header is matched case-insensitively against :data:`PATH_COLUMNS` and
    :data:`LABEL_COLUMNS`; unknown headers fall back to the first and second
    column. Labels may be integer ids or class names. Relative paths are
    resolved against ``root`` when given (otherwise left relative to the CWD).
    """
    name_to_idx = {name: i for i, name in enumerate(class_names)}
    paths: list[str] = []
    labels: list[int] = []

    # utf-8-sig transparently strips a BOM written by spreadsheet tools.
    with csv_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"{csv_path}: empty CSV")
        path_col = _pick_column(reader.fieldnames, PATH_COLUMNS, 0)
        label_col = _pick_column(reader.fieldnames, LABEL_COLUMNS, 1)
        if path_col == label_col:
            raise ValueError(f"{csv_path}: path and label resolve to the same column {path_col!r}")

        for line_no, row in enumerate(reader, start=2):
            raw_path = (row.get(path_col) or "").strip()
            raw_label = (row.get(label_col) or "").strip()
            if not raw_path and not raw_label:
                continue  # tolerate blank lines
            if raw_label.lstrip("-").isdigit():
                label = int(raw_label)
            elif raw_label in name_to_idx:
                label = name_to_idx[raw_label]
            else:
                raise ValueError(f"{csv_path}:{line_no}: unknown label {raw_label!r}")
            if not 0 <= label < len(class_names):
                raise ValueError(
                    f"{csv_path}:{line_no}: label {label} out of range [0, {len(class_names)})"
                )

            p = Path(raw_path)
            if root is not None and not p.is_absolute():
                p = root / p
            paths.append(str(p))
            labels.append(label)

    if not paths:
        raise ValueError(f"{csv_path}: no data rows")
    return Split(paths=paths, labels=labels)


def load_image(path: str | Path | tf.Tensor, img_size: int = IMG_SIZE) -> tf.Tensor:
    """Decode an image to ``[img_size, img_size, 3]`` float32 in ``[0, 1]``.

    Uses aspect-preserving letterbox resizing (zero padding), matching Go's
    ``dataset.LoadImageNHWC``. Split images are already 128x128, so for them
    the resize is a no-op.
    """
    import tensorflow as tf

    raw = tf.io.read_file(path if isinstance(path, tf.Tensor) else str(path))
    img = tf.io.decode_image(raw, channels=CHANNELS, expand_animations=False)
    img = tf.image.convert_image_dtype(img, tf.float32)  # uint8 [0, 255] -> [0, 1]
    img = tf.image.resize_with_pad(img, img_size, img_size)
    img.set_shape([img_size, img_size, CHANNELS])
    return img


def make_dataset(
    split: Split,
    batch_size: int,
    *,
    shuffle: bool = False,
    seed: int = SEED,
    img_size: int = IMG_SIZE,
) -> tf.data.Dataset:
    """Build a batched, prefetched ``(image, label)`` dataset for a split."""
    import tensorflow as tf

    ds = tf.data.Dataset.from_tensor_slices((split.paths, split.labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(split), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(
        lambda p, y: (load_image(p, img_size), y),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
