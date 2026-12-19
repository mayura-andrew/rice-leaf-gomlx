"""Keras counterpart of the GoMLX ``rice_cnn_v2`` rice leaf disease classifier.

Modules:
    config   -- shared constants (input size, architecture, seed, defaults)
    data     -- split-manifest / class-map readers and ``tf.data`` pipelines
    model    -- ``build_rice_cnn_v2`` (1-to-1 with ``go/internal/model/cnn.go``)
    metrics  -- evaluation, CSV export and monochrome report figures
    preprocess -- NumPy port of the Go raw-photo pipeline (bit-exact)
    serve    -- Flask backend for the shared web UI (same API as Go go/cmd/serve)
    cli      -- command-line entry point (train / evaluate / predict)
"""

__version__ = "0.2.0"
