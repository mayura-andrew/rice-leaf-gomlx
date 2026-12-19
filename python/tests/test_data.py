"""Split-manifest and class-map readers."""

import json

import numpy as np
import pytest

from conftest import SPLITS_DIR
from rice_leaf.data import Split, load_class_names, load_split_csv


def write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


# --- classes.json ----------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {"1": "b", "0": "a", "2": "c"},  # Go go/cmd/prepare format (unordered keys)
        ["a", "b", "c"],
        {"classes": ["a", "b", "c"]},
    ],
)
def test_load_class_names_formats(tmp_path, payload):
    p = write(tmp_path / "classes.json", json.dumps(payload))
    assert load_class_names(p) == ["a", "b", "c"]


@pytest.mark.parametrize(
    "payload",
    [{"0": "a", "2": "c"}, {"zero": "a"}, [], {"0": "a", "1": "a"}, "abc"],
)
def test_load_class_names_rejects_invalid(tmp_path, payload):
    p = write(tmp_path / "classes.json", json.dumps(payload))
    with pytest.raises(ValueError):
        load_class_names(p)


# --- split CSVs ------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "path,label_id,class_name\nx/a.png,0,class_0\nx/b.png,3,class_3\n",  # Go go/cmd/prepare
        " Path , Label \nx/a.png,0\nx/b.png,3\n",  # case + spaces
        "\ufefffilepath,class_id\nx/a.png,0\nx/b.png,3\n",  # BOM
        "image,class_name\nx/a.png,class_0\nx/b.png,class_3\n",  # names as labels
        "foo,bar\nx/a.png,0\n\nx/b.png,3\n",  # positional + blank
    ],
)
def test_load_split_csv_header_variations(tmp_path, class_names, text):
    split = load_split_csv(write(tmp_path / "s.csv", text), class_names)
    assert split.paths == ["x/a.png", "x/b.png"]
    assert split.labels == [0, 3]
    assert len(split) == 2


def test_load_split_csv_root(tmp_path, class_names):
    p = write(tmp_path / "s.csv", "path,label_id\nrel/a.png,1\n/abs/b.png,2\n")
    split = load_split_csv(p, class_names, root=tmp_path)
    assert split.paths == [str(tmp_path / "rel/a.png"), "/abs/b.png"]


@pytest.mark.parametrize(
    "text",
    [
        "",  # empty file
        "path,label_id\n",  # header only
        "path,label_id\na.png,10\n",  # out of range
        "path,label_id\na.png,-1\n",  # negative
        "path,label_id\na.png,unknown\n",  # unknown class name
        "path\na.png\n",  # no label column
    ],
)
def test_load_split_csv_rejects_invalid(tmp_path, class_names, text):
    with pytest.raises(ValueError):
        load_split_csv(write(tmp_path / "s.csv", text), class_names)


@pytest.mark.skipif(not (SPLITS_DIR / "classes.json").exists(), reason="data/splits not present")
def test_repository_splits_are_readable():
    """Read-only guard on the committed GoMLX splits (seed 42)."""
    names = load_class_names(SPLITS_DIR / "classes.json")
    assert len(names) == 10 and names[2] == "healthy"
    sizes = {
        s: len(load_split_csv(SPLITS_DIR / f"{s}.csv", names)) for s in ("train", "val", "test")
    }
    assert sizes["test"] == 1005
    assert all(n > 0 for n in sizes.values())


# --- tf.data pipeline --------------------------------------------------------


def test_make_dataset_letterbox(tmp_path):
    pytest.importorskip("tensorflow")
    from PIL import Image

    from rice_leaf.data import make_dataset

    paths = []
    for i, size in enumerate([(200, 100), (128, 128), (64, 96)]):
        p = tmp_path / f"img{i}.png"
        Image.new("RGB", size, (255, 128, 0)).save(p)
        paths.append(str(p))

    ds = make_dataset(Split(paths=paths, labels=[0, 1, 2]), batch_size=2)
    batches = list(ds.as_numpy_iterator())
    assert [b[0].shape for b in batches] == [(2, 128, 128, 3), (1, 128, 128, 3)]
    imgs = np.concatenate([b[0] for b in batches])
    assert imgs.dtype == np.float32 and imgs.min() >= 0.0 and imgs.max() <= 1.0
    assert imgs[0, 0, 64].tolist() == [0.0, 0.0, 0.0]  # letterbox padding
    np.testing.assert_allclose(imgs[0, 64, 64], [1.0, 128 / 255, 0.0], atol=1e-2)
    assert np.concatenate([b[1] for b in batches]).tolist() == [0, 1, 2]
