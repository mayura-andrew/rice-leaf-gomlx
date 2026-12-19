"""Metric computation, CSV export and monochrome figures."""

import csv

import numpy as np
import pytest
from PIL import Image

from rice_leaf.metrics import (
    HISTORY_HEADER,
    evaluate_predictions,
    plot_confusion_matrix,
    plot_learning_curves,
    save_confusion_csv,
    save_history_csv,
)


@pytest.fixture
def cm10() -> np.ndarray:
    rng = np.random.default_rng(42)
    cm = rng.integers(0, 5, size=(10, 10))
    np.fill_diagonal(cm, rng.integers(50, 120, size=10))
    return cm


@pytest.fixture
def history() -> dict[str, list[float]]:
    return {
        "loss": [1.4, 1.0, 0.8],
        "accuracy": [0.5, 0.66, 0.74],
        "val_loss": [0.94, 0.88, 0.70],
        "val_accuracy": [0.70, 0.72, 0.79],
    }


def assert_grayscale_png(path):
    assert path.stat().st_size > 0
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)
    # Monochrome: every pixel has R == G == B.
    assert np.abs(rgb[..., 0] - rgb[..., 1]).max() <= 1
    assert np.abs(rgb[..., 1] - rgb[..., 2]).max() <= 1


def test_evaluate_predictions():
    names = ["a", "b", "c"]
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 0]
    r = evaluate_predictions(y_true, y_pred, names)
    assert r.accuracy == pytest.approx(4 / 6)
    np.testing.assert_array_equal(r.confusion, [[1, 1, 0], [0, 2, 0], [1, 0, 1]])
    f1 = [2 * p * q / (p + q) for p, q in [(0.5, 0.5), (2 / 3, 1.0), (1.0, 0.5)]]
    assert r.macro_f1 == pytest.approx(np.mean(f1))
    assert "Overall Accuracy: 66.67% (6 test images)" in r.summary(6)


def test_evaluate_predictions_includes_absent_classes(class_names):
    r = evaluate_predictions([0, 1], [0, 1], class_names)
    assert r.confusion.shape == (10, 10)


def test_evaluate_predictions_rejects_mismatch():
    with pytest.raises(ValueError):
        evaluate_predictions([0, 1], [0], ["a", "b"])


def test_save_confusion_csv_matches_go_layout(tmp_path, cm10, class_names):
    out = tmp_path / "nested" / "cm.csv"
    save_confusion_csv(cm10, class_names, out)
    rows = list(csv.reader(out.open()))
    assert rows[0] == ["actual/predicted", *class_names]
    assert len(rows) == 11
    assert rows[3] == [class_names[2], *(str(v) for v in cm10[2])]


def test_save_confusion_csv_rejects_bad_shape(tmp_path, class_names):
    with pytest.raises(ValueError):
        save_confusion_csv(np.zeros((3, 3), dtype=int), class_names, tmp_path / "cm.csv")


def test_save_history_csv(tmp_path, history):
    out = tmp_path / "h.csv"
    save_history_csv(history, out)
    rows = list(csv.reader(out.open()))
    assert tuple(rows[0]) == HISTORY_HEADER
    assert rows[1] == ["1", "1.400000", "0.500000", "0.940000", "0.700000"]
    assert len(rows) == 4


def test_plot_confusion_matrix_monochrome(tmp_path, cm10, class_names):
    out = tmp_path / "cm.png"
    plot_confusion_matrix(cm10, class_names, out)
    assert_grayscale_png(out)


def test_plot_learning_curves_monochrome(tmp_path, history):
    out = tmp_path / "curves.png"
    plot_learning_curves(history, out)
    assert_grayscale_png(out)
