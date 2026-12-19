#!/usr/bin/env python3
"""Backward-compatible entry point for the Keras rice_cnn_v2 pipeline.

    python python/train_keras.py [--epochs 15 --batch-size 32 --lr 1e-3 ...]

The implementation lives in the ``rice_leaf`` package (python/src/rice_leaf);
this wrapper makes it runnable without ``pip install``.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from rice_leaf.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
