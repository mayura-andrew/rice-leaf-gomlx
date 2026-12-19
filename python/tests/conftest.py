"""Shared pytest configuration: force CPU and quiet TensorFlow logging
before any test module imports TensorFlow."""

import os
from pathlib import Path

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = REPO_ROOT / "data" / "splits"


@pytest.fixture
def class_names() -> list[str]:
    return [f"class_{i}" for i in range(10)]
