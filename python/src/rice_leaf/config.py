"""Shared constants and run configuration.

Everything here mirrors the GoMLX implementation and must stay in sync with
``go/internal/dataset/preprocess.go`` and ``go/internal/model/cnn.go``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# --- Data ------------------------------------------------------------------
IMG_SIZE = 128
CHANNELS = 3
NUM_CLASSES = 10
SEED = 42

# --- Architecture (rice_cnn_v2) ---------------------------------------------
CONV_FILTERS: tuple[int, ...] = (16, 32, 64, 128)
KERNEL_SIZE = 3
BN_MOMENTUM = 0.9
BN_EPSILON = 1e-5
DENSE_UNITS = 64
DROPOUT_RATE = 0.3

# Parameter counts asserted by the test-suites of both implementations.
EXPECTED_TRAINABLE_PARAMS = 106_826
EXPECTED_NON_TRAINABLE_PARAMS = 480  # BatchNorm moving mean + variance

HEALTHY_CLASS = "healthy"


@dataclass(frozen=True)
class TrainConfig:
    """Hyper-parameters and paths for a training / evaluation run."""

    splits_dir: Path = Path("data/splits")
    model_out: Path = Path("checkpoints/keras_cnn_v2.keras")
    report_dir: Path = Path("report")
    epochs: int = 15
    batch_size: int = 32
    learning_rate: float = 1e-3
    seed: int = SEED

    def __post_init__(self) -> None:
        if self.epochs <= 0 or self.batch_size <= 0 or self.learning_rate <= 0:
            raise ValueError(
                "epochs, batch_size and learning_rate must be positive, got "
                f"{self.epochs}, {self.batch_size}, {self.learning_rate}"
            )

    @property
    def classes_json(self) -> Path:
        return self.splits_dir / "classes.json"

    def split_csv(self, name: str) -> Path:
        """Path of ``train``, ``val`` or ``test`` split manifest."""
        return self.splits_dir / f"{name}.csv"
