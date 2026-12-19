"""Evaluation metrics, CSV export and monochrome (LNCS-friendly) figures.

CSV layouts match the Go side: ``report/confusion_matrix.csv`` and
``report/training_history.csv``.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: never require a display

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score

HISTORY_HEADER = ("epoch", "train_loss", "train_acc", "val_loss", "val_acc")


@dataclass(frozen=True)
class EvalResult:
    """Held-out evaluation summary."""

    accuracy: float  # in [0, 1]
    macro_f1: float  # in [0, 1]
    confusion: np.ndarray  # [num_classes, num_classes], rows = actual
    report: str  # sklearn classification report

    def summary(self, n: int) -> str:
        return (
            f"Overall Accuracy: {self.accuracy * 100:.2f}% ({n} test images) | "
            f"Macro F1: {self.macro_f1 * 100:.2f}%"
        )


def evaluate_predictions(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str],
) -> EvalResult:
    """Compute accuracy, macro F1, the full confusion matrix and a text report.

    All classes are included even if absent from ``y_true``/``y_pred``, so the
    matrix is always ``len(class_names)`` square.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape or yt.ndim != 1 or yt.size == 0:
        raise ValueError(
            f"y_true/y_pred must be equal-length non-empty 1-D, got {yt.shape}, {yp.shape}"
        )
    labels = list(range(len(class_names)))
    return EvalResult(
        accuracy=float(np.mean(yt == yp)),
        macro_f1=float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)),
        confusion=confusion_matrix(yt, yp, labels=labels),
        report=classification_report(
            yt, yp, labels=labels, target_names=list(class_names), digits=4, zero_division=0
        ),
    )


def save_history_csv(history: Mapping[str, Sequence[float]], out_path: Path) -> None:
    """Write Keras ``History.history`` in the Go ``training_history.csv`` layout."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    keys = ("loss", "accuracy", "val_loss", "val_accuracy")
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HISTORY_HEADER)
        for i, values in enumerate(zip(*(history[k] for k in keys), strict=True), start=1):
            writer.writerow([i, *(f"{v:.6f}" for v in values)])


def save_confusion_csv(cm: np.ndarray, class_names: Sequence[str], out_path: Path) -> None:
    """Write a confusion matrix in the Go ``confusion_matrix.csv`` layout."""
    if cm.shape != (len(class_names), len(class_names)):
        raise ValueError(
            f"confusion matrix shape {cm.shape} does not match {len(class_names)} classes"
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["actual/predicted", *class_names])
        for name, row in zip(class_names, cm, strict=True):
            writer.writerow([name, *(int(v) for v in row)])


def plot_learning_curves(history: Mapping[str, Sequence[float]], out_path: Path) -> None:
    """Save loss/accuracy curves as a grayscale figure suitable for LNCS papers."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.8), dpi=200)

    panels = (
        (ax1, "loss", "val_loss", 1.0, "Cross-Entropy Loss", "Loss"),
        (ax2, "accuracy", "val_accuracy", 100.0, "Classification Accuracy", "Accuracy (%)"),
    )
    for ax, train_key, val_key, scale, title, ylabel in panels:
        ax.plot(
            epochs,
            [v * scale for v in history[train_key]],
            color="black",
            linestyle="-",
            marker="o",
            ms=3,
            label="Train",
        )
        ax.plot(
            epochs,
            [v * scale for v in history[val_key]],
            color="0.45",
            linestyle="--",
            marker="s",
            ms=3,
            label="Validation",
        )
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    out_path: Path,
    title: str = "Held-Out Test Confusion Matrix (Keras rice_cnn_v2)",
) -> None:
    """Save an annotated grayscale confusion-matrix heatmap."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.8, 6.8), dpi=200)
    im = ax.imshow(cm, interpolation="nearest", cmap="Greys")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    labels = [c.replace("_", " ") for c in class_names]
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_ylabel("Actual Class")
    ax.set_xlabel("Predicted Class")
    ax.set_title(title)

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                f"{cm[i, j]}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
