#!/usr/bin/env python3
"""Serve the shared web UI (web/index.html) with the Keras backend.

    python python/serve_keras.py [--port 8081 --model checkpoints/keras_cnn_v2.keras]

Same UI and /api/predict contract as Go's go/cmd/serve. The implementation lives
in python/src/rice_leaf/serve.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

try:
    from rice_leaf.serve import main
except ModuleNotFoundError as e:  # e.g. Flask not installed yet
    sys.exit(f'error: {e}. Install the Python dependencies: pip install -e "python[dev]"')

if __name__ == "__main__":
    raise SystemExit(main())
