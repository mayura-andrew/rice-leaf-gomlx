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

# Normalization after each convolution: BatchNorm (v2) or the batch-independent
# LayerNorm / RMSNorm over channels (v3 ablation). Mirrors Go ``-norm``.
NORMS: tuple[str, ...] = ("batch", "layer", "rms")
DEFAULT_NORM = "batch"
NORM_EPSILON = 1e-5

# Parameter counts asserted by the test-suites of both implementations.
EXPECTED_TRAINABLE_PARAMS = 106_826
EXPECTED_NON_TRAINABLE_PARAMS = 480  # BatchNorm moving mean + variance
EXPECTED_PARAMS: dict[str, tuple[int, int]] = {  # (trainable, non-trainable)
    "batch": (106_826, 480),
    "layer": (106_826, 0),  # same gamma/beta, no running statistics
    "rms": (106_586, 0),  # gamma only: 240 fewer (no beta)
}


def default_model_out(norm: str) -> Path:
    """Default ``.keras`` path: the v2 model for BatchNorm, a v3 file otherwise."""
    if norm == DEFAULT_NORM:
        return Path("checkpoints/keras_cnn_v2.keras")
    return Path(f"checkpoints/keras_cnn_v3_{norm}.keras")


def default_report_dir(norm: str) -> Path:
    """Default report directory; v3 runs never write into ``report/`` itself."""
    return Path("report") if norm == DEFAULT_NORM else Path(f"report/v3_{norm}")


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
