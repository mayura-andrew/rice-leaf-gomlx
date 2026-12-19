# rice-leaf (Keras)

The Keras version of the GoMLX `rice_cnn_v2` rice leaf disease classifier.
It uses the same splits (`data/splits/`), the same architecture and the same parameter count (106,826 trainable).

```sh
pip install -e "python[dev]"          # run from the repository root
python python/train_keras.py --help   # train / evaluate / predict
python python/serve_keras.py          # shared web UI on http://localhost:8081
```

The project README at the repository root has the full documentation.
