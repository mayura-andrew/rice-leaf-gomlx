# Rice Leaf Disease Classification: GoMLX & Keras

[![CI](https://github.com/mayura-andrew/rice-leaf-gomlx/actions/workflows/ci.yml/badge.svg)](https://github.com/mayura-andrew/rice-leaf-gomlx/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A 10-class rice leaf disease classifier, built twice with **identical
architecture, data splits and preprocessing**:

* **Go + [GoMLX](https://github.com/gomlx/gomlx)**: layers, BatchNorm, softmax and
  cross-entropy are implemented from first principles on GoMLX's graph API and run
  on CPU via XLA/PJRT. A small web UI serves predictions.
* **Python + TensorFlow/Keras**: a 1-to-1 reference implementation trained on the
  exact same split manifests.

Coursework for OUSL EEI6278.

## Problem

Given a photo of a rice leaf, predict one of 10 classes:

| id | class | id | class |
|---:|---|---:|---|
| 0 | bacterial_leaf_blight | 5 | narrow_brown_spot |
| 1 | brown_spot | 6 | neck_blast |
| 2 | healthy | 7 | rice_hispa |
| 3 | leaf_blast | 8 | sheath_blight |
| 4 | leaf_scald | 9 | tungro |

6,712 images, stratified **70 / 15 / 15** with seed 42 →
**4,700 train / 1,007 val / 1,005 test** (`data/splits/*.csv`).

## Repository layout

```
.
├── go.mod, go.sum           Go module (kept at the root so commands run from here)
├── go/                      all Go code
│   ├── cmd/                 entry points (each a `package main`)
│   │   ├── check_backend/   print the active GoMLX backend
│   │   ├── inspect/         per-class image counts and sizes for data/raw
│   │   ├── prepare/         resize + bilateral filter + SSIM gate → data/processed, data/splits
│   │   ├── train/           train rice_cnn_v2 (Adam, per-epoch val + checkpoint)
│   │   ├── eval/            test-set confusion matrix, per-class P/R/F1, macro F1
│   │   └── serve/           shared web UI with the GoMLX backend
│   └── internal/            packages private to this module
│       ├── dataset/         image I/O, letterbox resize, bilateral filter, PSNR/SSIM,
│       │                    split CSV + classes.json readers, GoMLX dataset loader
│       ├── scratch/         first-principles layers: Conv2D, BatchNorm2D, Dense,
│       │                    pooling, ReLU, (log-)softmax, sparse cross-entropy
│       ├── model/           rice_cnn_v2 definition + checkpoint-backed Predictor
│       └── metrics/         confusion matrix, precision/recall/F1, CSV export
├── web/index.html           single-page UI, served by both backends
├── scripts/
│   └── setup_data.sh        fetch + extract dataset, inspect, run prepare
├── python/
│   ├── pyproject.toml       package metadata, ruff + pytest config
│   ├── environment.yml      conda environment (Python 3.11, TF CPU)
│   ├── train_keras.py       train / evaluate / predict CLI wrapper
│   ├── serve_keras.py       shared web UI with the Keras backend
│   ├── src/rice_leaf/       config · data · model · metrics · preprocess · serve · cli
│   └── tests/               pytest suite (parity, data, metrics, preprocessing, HTTP API)
├── testdata/parity/         golden fixture checked by both Go and Python tests
├── data/
│   ├── splits/              train/val/test.csv + classes.json (tracked; shared by Go & Python)
│   ├── samples/             before/after preprocessing examples
│   ├── demo_unseen/         images for UI demos
│   ├── raw/rice_data_set/   original images, one folder per class (git-ignored)
│   └── processed/           128×128 filtered PNGs from go/cmd/prepare (git-ignored)
├── checkpoints/             trained models (git-ignored; `make download-models`)
└── report/                  published metrics (CSV) and figures
```

## Pipeline & architecture

**Preprocessing** (`go/internal/dataset`, used by `prepare` and both web backends):
aspect-preserving letterbox resize to 128×128 (bilinear, zero padding) →
bilateral filter (d = 9, σ<sub>color</sub> = σ<sub>space</sub> = 75) →
if SSIM vs. the unfiltered image < 0.85, re-filter with σ = 35 →
float32 in [0, 1]. `python/src/rice_leaf/preprocess.py` is a NumPy port of this
pipeline. On the shared fixture in `testdata/parity/` it produces bit-identical
output, and both test suites check it.

**rice_cnn_v2**: same in both frameworks:

```
Input 128×128×3
4 × [ Conv2D 3×3 same (+bias) → BatchNorm (momentum 0.9, ε 1e-5) → ReLU → MaxPool 2×2 ]
     channels 16 → 32 → 64 → 128            (128² → 64² → 32² → 16² → 8²)
GlobalAvgPool → Dense 64 → ReLU → Dropout 0.3 → Dense 10 (raw logits)
Loss: sparse categorical cross-entropy on logits · Optimizer: Adam (lr 1e-3), batch 32, 15 epochs
```

**Parameters: 106,826 trainable + 480 non-trainable** (BatchNorm running
mean/variance). Both test suites check these counts
(`go/internal/model/cnn_test.go`, `python/tests/test_model.py`). The Go test also
checks that every variable scope and shape matches the saved
`checkpoints/rice_cnn_v2` manifest.

| GoMLX scope | Keras layer | shape |
|---|---|---|
| `conv1…conv4/{kernel,bias}` | `conv1…conv4` | `[3,3,in,out]`, `[out]` |
| `bn1…bn4/{gamma,beta,running_mean,running_var}` | `bn1…bn4` | `[C]` |
| `dense1/{weights,bias}` | `dense1` | `[128,64]`, `[64]` |
| `logits/{weights,bias}` | `logits` | `[64,10]`, `[10]` |

### Normalization ablation (v3): BatchNorm vs LayerNorm vs RMSNorm

BatchNorm depends on batch statistics, which are noisy with small batches and
small datasets, and it behaves differently in training and inference. The v3
ablation swaps it for batch-independent normalization over the channel axis,
computed per image and spatial position. Nothing else changes.

| `-norm` / `--norm` | Layer | Scopes / layer names | Trainable | Non-trainable |
|---|---|---|---:|---:|
| `batch` (default, v2) | BatchNorm (momentum 0.9, ε 1e-5) | `bn1…bn4` | 106,826 | 480 |
| `layer` | LayerNorm, axis −1, ε 1e-5: γ, β per channel | `ln1…ln4` | 106,826 | 0 |
| `rms` | RMSNorm, axis −1, ε 1e-5: γ only | `rms1…rms4` | 106,586 | 0 |

Go: `scratch.LayerNorm2D` / `scratch.RMSNorm2D` in
`go/internal/scratch/layers.go`. Keras: `LayerNormalization(axis=-1)` and a
serializable `RMSNorm2D` layer in `python/src/rice_leaf/model.py`. Both test
suites check the parameter counts above.

```sh
make train-v3-go V3_NORM=layer   # → checkpoints/rice_cnn_v3_layer, report/v3_layer/training_history.csv
make eval-v3-go  V3_NORM=layer   # → report/v3_layer/confusion_matrix.csv
make train-v3-py V3_NORM=layer   # → checkpoints/keras_cnn_v3_layer.keras, report/v3_layer/keras_*
make eval-v3-py  V3_NORM=layer
```

Use `V3_NORM=rms` for RMSNorm. The v2 checkpoints and `report/*.csv` are never
written by these runs:

- Non-batch norms default to their own `v3_<norm>` paths.
- Go `train` refuses to resume a checkpoint directory trained with a
  different `-norm`.
- Keras refuses to overwrite an existing model without `--overwrite`.

`eval`, `serve` and `serve_keras.py` detect the normalization from the saved
model, so a v3 model can be served with `-name rice_cnn_v3_layer` or
`--model checkpoints/keras_cnn_v3_layer.keras`. `/api/info` reports `norm`.

## Quickstart

Run everything from the repository root. `make help` lists every target.

### Pre-trained models

To try the web UI or evaluate without training, download both trained models
(~5 MB, attached to the
[v1.0.0 release](https://github.com/mayura-andrew/rice-leaf-gomlx/releases/tag/v1.0.0)):

```sh
make download-models    # → checkpoints/rice_cnn_v2/ and checkpoints/keras_cnn_v2.keras
```

Serving and single-image prediction only need these models. Evaluation and
training also need the dataset (next section).

### Dataset setup

The trained checkpoints and the committed `data/splits/` only need the images
themselves. One command fetches and prepares them:

```sh
make setup-data          # or: ./scripts/setup_data.sh
```

[`scripts/setup_data.sh`](scripts/setup_data.sh) runs four steps:

1. **Get the archive.** It uses `data/rice_leaf_dataset.zip` if present.
   Otherwise it downloads the ~2 GB archive from Google Drive with `gdown`,
   installing `gdown` in a throwaway virtualenv if it isn't on your `PATH`.
2. **Extract** into `data/raw/rice_data_set/<class>/`, renaming the archive's
   top-level folder to the path `go/cmd/prepare` expects.
3. **Audit** with `go/cmd/inspect`: per-class counts, sizes and unreadable files.
   You should see 6,712 valid images across 10 folders.
4. **Preprocess and split** with `go/cmd/prepare`. This writes `data/processed/`,
   `data/samples/` and `data/splits/`.

The script is safe to re-run: each step is skipped when its output already
exists.

| Option | Effect |
|---|---|
| `--skip-preprocess` | stop after extraction (steps 1–2) |
| `--force` | re-extract and **regenerate `data/splits/`**. Seed 42 reproduces the same splits for the same images, but the checkpoints were trained on these splits, so use it with care |

With make, pass options through `ARGS`, e.g.
`make setup-data ARGS=--skip-preprocess`. Requirements: `bash`, `unzip`,
`go`, and `python3` (only if a download is needed).

### Go (GoMLX)

Requires the Go version in `go.mod`. The default backend is XLA CPU (PJRT); set
`GOMLX_BACKEND=go` for the pure-Go backend.

```sh
make check-backend              # confirm the backend
make test-go                    # unit tests (no dataset needed)
make serve                      # web UI at http://localhost:8080 (see "Web UI" below)
make eval-go                    # test-set metrics → report/runs/rice_cnn_v2_confusion_matrix.csv
```

To train a new model once [the dataset is set up](#dataset-setup):

```sh
make train-go                   # writes checkpoints/rice_cnn_dev (never touches rice_cnn_v2)
make eval-go MODEL=rice_cnn_dev
```

`make inspect` and `make prepare` run steps 3 and 4 of the setup on their own.

### Python (Conda + TensorFlow/Keras)

```sh
conda env create -f python/environment.yml
conda activate rice-leaf
pip install -e "python[dev]"

make test-py                    # pytest (builds the model, no training)
make train-py                   # → checkpoints/keras_cnn_dev.keras, reports in report/runs/
make eval-py                    # evaluate checkpoints/keras_cnn_v2.keras on the test split
make predict-py IMG=data/demo_unseen/<image>
make serve-py                   # web UI at http://localhost:8081 (see "Web UI" below)
```

`python python/train_keras.py --help` lists every option. The script runs on CPU
by default (`CUDA_VISIBLE_DEVICES=-1`); pass `--gpu` to allow a GPU. Training
refuses to replace an existing `--model-out` unless you pass `--overwrite`.

### Web UI (shared by both backends)

`web/index.html` is a single static page. The GoMLX and Keras servers both
serve it and implement the same HTTP API, so the page works unchanged with
either backend:

```sh
make serve        # GoMLX backend → http://localhost:8080
make serve-py     # Keras backend → http://localhost:8081
make serve-both   # both at once, for side-by-side demos (Ctrl-C stops both)
```

| Endpoint | Description |
|---|---|
| `GET /` | the UI (static files from `web/`) |
| `GET /api/info` | `{"backend", "framework", "model", "runtime", "num_classes"}`; the page uses it to label which backend is answering |
| `POST /api/predict` | multipart field `image` → `{"predicted_class", "confidence", "is_healthy", "top3": [{"class", "confidence"}, …]}` |

Errors are plain text with the same status codes on both servers: `405` for a
wrong method, `400` for a bad upload or unreadable image, `500` for inference
failures.

| | GoMLX (`go/cmd/serve`) | Keras (`python/serve_keras.py`) |
|---|---|---|
| Server | Go `net/http` | Flask app on Waitress (WSGI) |
| Model | `checkpoints/rice_cnn_v2` | `checkpoints/keras_cnn_v2.keras` |
| Preprocessing | `dataset.PreprocessForInference` | `rice_leaf.preprocess` (bit-exact port) |
| Options | `-addr`, `-name`, `-checkpoints`, `-web` | `--host`, `--port`, `--model`, `--web-dir`, `--threads`, `--gpu` |
| Contract tests | `go/cmd/serve/main_test.go` | `python/tests/test_serve.py` |

**Sharing:** both servers listen on all interfaces by default, so other devices
on your network can open `http://<your-ip>:8080` or `:8081`. Neither has
authentication. To share outside your network, put a tunnelling or
reverse-proxy service in front of the port rather than exposing it directly.

To add a third backend, serve `web/` and implement the three endpoints above.

### Quality checks

```sh
make fmt      # gofmt + ruff format
make lint     # golangci-lint (.golangci.yml) + ruff (python/pyproject.toml)
make test     # go test ./... + pytest
make check    # all of the above + go vet + go build (what CI runs)
```

## Results

Held-out test set (1,005 images) after 15 epochs. GoMLX is evaluated at its
final (epoch 15) checkpoint; Keras at its best-validation-loss checkpoint
(epoch 14):

| Model | Framework | Params (trainable) | Test accuracy | Macro F1 |
|---|---|---:|---:|---:|
| `rice_cnn_v2` | Go + GoMLX (XLA CPU) | 106,826 | **84.68 %** | **84.10 %** |
| `rice_cnn_v2` | Python + Keras (TF 2.22 CPU) | 106,826 | **85.27 %** | **84.51 %** |

GoMLX artefacts: `report/confusion_matrix.csv`, `report/training_history.csv`.
Keras artefacts: `report/keras_*.csv` / `.png`.

Both models use the same splits and architecture but were trained
independently (different initialisation and data-loader shuffling), so their
individual predictions can differ even though their test scores are close.

## References

* M. Dutta, M. S. U. Sujan, M. U. Mojumdar, N. R. Chakraborty, A. Al Marouf, et al.,
  "Rice Leaf Disease Classification: A Comparative Approach Using Convolutional
  Neural Network (CNN), Cascading Autoencoder with Attention Residual U-Net
  (CAAR-U-Net), and MobileNet-V2 Architectures," *Technologies*, 12(11), 214, 2024.
  doi:[10.3390/technologies12110214](https://doi.org/10.3390/technologies12110214)
* M. T. Y. Tanny, M. E. Biswas, A. Akter, C. K. Modok, M. H. N. Nipu, et al.,
  "Customized EfficientNet: A Transfer Learning Approach for Rice Leaf Disease
  Classification with Advanced Resizing and Augmentation," in *Proc. Int. Conf. on
  Electrical, Computer and Communication Engineering (ECCE)*, 2025.
  doi:[10.1109/ECCE64574.2025.11013880](https://doi.org/10.1109/ECCE64574.2025.11013880)
* GoMLX: <https://github.com/gomlx/gomlx>

## License

[MIT](LICENSE) © 2026 Mayura Andrew. The rice leaf image dataset is not
included and is subject to its own terms.
