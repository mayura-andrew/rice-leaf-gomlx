# Rice leaf disease classifier: GoMLX + Keras developer workflow.
# Run `make` (or `make help`) to list targets.
#
# Safety: targets that write outputs default to NEW locations so the
# published checkpoints (checkpoints/rice_cnn_v2, checkpoints/keras_cnn_v2.keras)
# and results (report/*.csv) are never overwritten. Override the variables
# below to change that explicitly.

.DEFAULT_GOAL := help
SHELL := /bin/bash

# ---- Tools -----------------------------------------------------------------
GO     ?= go
PYTHON ?= python
GOLANGCI_LINT_VERSION ?= v2.16.0
GOLANGCI_LINT ?= $(GO) run github.com/golangci/golangci-lint/v2/cmd/golangci-lint@$(GOLANGCI_LINT_VERSION)
RUFF   ?= $(PYTHON) -m ruff
PYTEST ?= $(PYTHON) -m pytest

# ---- Run configuration (no trailing comments: they would add spaces) ------
# Go checkpoint used by eval-go / serve, and the one written by train-go.
MODEL      ?= rice_cnn_v2
TRAIN_NAME ?= rice_cnn_dev
# Keras model used by eval-py / predict-py, and the one written by train-py.
KERAS_MODEL ?= checkpoints/keras_cnn_v2.keras
KERAS_TRAIN ?= checkpoints/keras_cnn_dev.keras
# Normalization for train-go / train-py (batch = v2 BatchNorm).
NORM   ?= batch
# Normalization for the v3 ablation targets: layer or rms.
V3_NORM ?= layer
EPOCHS ?= 15
BATCH  ?= 32
LR     ?= 0.001
ADDR   ?= :8080
# Port of the Keras web backend (serve-py); differs from ADDR so both can run.
PY_PORT ?= 8081
GO_PORT  = $(lastword $(subst :, ,$(ADDR)))
# Pre-trained models published as a GitHub release asset.
MODELS_URL ?= https://github.com/mayura-andrew/rice-leaf-gomlx/releases/download/v1.0.0/rice-leaf-models.zip
MODELS_ZIP := checkpoints/.rice-leaf-models.zip
# Output dir for make-driven train/eval runs (keeps report/*.csv untouched).
OUT ?= report/runs
BIN ?= bin

GO_FILES = $(shell $(GO) list -f '{{range .GoFiles}}{{$$.Dir}}/{{.}} {{end}}{{range .TestGoFiles}}{{$$.Dir}}/{{.}} {{end}}' ./...)

.PHONY: train-v3-go eval-v3-go train-v3-py eval-v3-py help fmt lint test check check-go check-py setup-data download-models \
        fmt-go lint-go vet-go test-go build-go check-backend inspect prepare train-go eval-go serve \
        fmt-py lint-py test-py train-py eval-py predict-py serve-py serve-both clean

help: ## Show this help
	@awk 'BEGIN {FS = ":.*## "} \
	  /^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) } \
	  /^[a-zA-Z0-9_-]+:.*## / { printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2 }' $(MAKEFILE_LIST)
	@printf "\nVariables (override with VAR=value):\n"
	@printf "  MODEL=%s TRAIN_NAME=%s EPOCHS=%s BATCH=%s LR=%s\n" "$(MODEL)" "$(TRAIN_NAME)" "$(EPOCHS)" "$(BATCH)" "$(LR)"
	@printf "  KERAS_MODEL=%s KERAS_TRAIN=%s OUT=%s\n" "$(KERAS_MODEL)" "$(KERAS_TRAIN)" "$(OUT)"

##@ Combined
fmt: fmt-go fmt-py ## Format Go and Python sources

lint: lint-go lint-py ## Lint Go and Python

test: test-go test-py ## Run Go and Python unit tests

check: check-go check-py ## Run every linter and test (CI entry point)

check-go: lint-go vet-go test-go build-go ## All Go checks

check-py: lint-py test-py ## All Python checks

##@ Data
download-models: ## Download pre-trained rice_cnn_v2 (GoMLX) + keras_cnn_v2 into checkpoints/ (never overwrites)
	@if [ -e checkpoints/rice_cnn_v2 ] || [ -e checkpoints/keras_cnn_v2.keras ]; then \
	  echo "checkpoints/rice_cnn_v2 or keras_cnn_v2.keras already exists; nothing downloaded."; exit 0; fi; \
	mkdir -p checkpoints && \
	curl -fL --progress-bar -o $(MODELS_ZIP) "$(MODELS_URL)" && \
	unzip -n $(MODELS_ZIP) -d . ; status=$$?; \
	rm -f checkpoints/.rice-leaf-models.zip; \
	[ $$status -eq 0 ] && echo "Models ready: checkpoints/rice_cnn_v2/ and checkpoints/keras_cnn_v2.keras"; \
	exit $$status

setup-data: ## Fetch + extract dataset, inspect, prepare splits (ARGS=--force / --skip-preprocess)
	./scripts/setup_data.sh $(ARGS)

##@ Go (GoMLX)
fmt-go: ## gofmt all Go files
	gofmt -w $(GO_FILES)

lint-go: ## golangci-lint (rules in .golangci.yml, includes gofmt check)
	$(GOLANGCI_LINT) run ./...

vet-go: ## go vet
	$(GO) vet ./...

test-go: ## Go unit tests (no dataset required)
	$(GO) test ./...

build-go: ## Build all commands into ./bin
	$(GO) build -o $(BIN)/ ./go/cmd/...

check-backend: ## Print the active GoMLX backend
	$(GO) run ./go/cmd/check_backend

inspect: ## Summarise the raw dataset (data/raw)
	$(GO) run ./go/cmd/inspect

prepare: ## Preprocess + split only (refuses to overwrite data/splits; pass ARGS=-force)
	$(GO) run ./go/cmd/prepare $(ARGS)

train-go: ## Train GoMLX model into checkpoints/TRAIN_NAME (resumes if present)
	@mkdir -p $(OUT)
	$(GO) run ./go/cmd/train -name $(TRAIN_NAME) -norm $(NORM) -epochs $(EPOCHS) -batch $(BATCH) -lr $(LR) \
	  -history $(OUT)/$(TRAIN_NAME)_history.csv

eval-go: ## Evaluate checkpoints/MODEL on the test split, CSV to OUT
	@mkdir -p $(OUT)
	$(GO) run ./go/cmd/eval -name $(MODEL) -out $(OUT)/$(MODEL)_confusion_matrix.csv

serve: ## Shared web UI with the GoMLX backend (checkpoints/MODEL) on ADDR
	$(GO) run ./go/cmd/serve -name $(MODEL) -addr $(ADDR)

##@ Python (TensorFlow / Keras)
fmt-py: ## ruff format + autofix imports
	$(RUFF) format python
	$(RUFF) check --select I --fix python

lint-py: ## ruff lint + format check (rules in python/pyproject.toml)
	$(RUFF) check python
	$(RUFF) format --check python

test-py: ## pytest (fast; builds the model, no training)
	$(PYTEST) python/tests

train-py: ## Train Keras model into KERAS_TRAIN, reports to OUT
	$(PYTHON) python/train_keras.py --norm $(NORM) --model-out $(KERAS_TRAIN) --report-dir $(OUT) \
	  --epochs $(EPOCHS) --batch-size $(BATCH) --lr $(LR)

eval-py: ## Evaluate KERAS_MODEL on the test split, reports to OUT
	$(PYTHON) python/train_keras.py --eval-only --model-out $(KERAS_MODEL) --report-dir $(OUT)

train-v3-go: ## v3 ablation: train GoMLX with V3_NORM (layer|rms) into checkpoints/rice_cnn_v3_<norm>
	$(GO) run ./go/cmd/train -norm $(V3_NORM) -epochs $(EPOCHS) -batch $(BATCH) -lr $(LR)

eval-v3-go: ## v3 ablation: evaluate checkpoints/rice_cnn_v3_<norm>, CSV to report/v3_<norm>/
	$(GO) run ./go/cmd/eval -name rice_cnn_v3_$(V3_NORM)

train-v3-py: ## v3 ablation: train Keras with V3_NORM into checkpoints/keras_cnn_v3_<norm>.keras
	$(PYTHON) python/train_keras.py --norm $(V3_NORM) --epochs $(EPOCHS) --batch-size $(BATCH) --lr $(LR)

eval-v3-py: ## v3 ablation: evaluate checkpoints/keras_cnn_v3_<norm>.keras, reports to report/v3_<norm>/
	$(PYTHON) python/train_keras.py --eval-only --norm $(V3_NORM)

predict-py: ## Classify one image: make predict-py IMG=path/to/leaf.jpg
	@test -n "$(IMG)" || { echo "usage: make predict-py IMG=path/to/leaf.jpg"; exit 2; }
	$(PYTHON) python/train_keras.py --predict $(IMG) --model-out $(KERAS_MODEL)

serve-py: ## Shared web UI with the Keras backend (KERAS_MODEL) on PY_PORT
	$(PYTHON) python/serve_keras.py --model $(KERAS_MODEL) --port $(PY_PORT)

##@ Combined demo
serve-both: ## Run both backends side by side (GoMLX on ADDR, Keras on PY_PORT); Ctrl-C stops both
	@for port in $(GO_PORT) $(PY_PORT); do \
	  if (exec 3<>/dev/tcp/127.0.0.1/$$port) 2>/dev/null; then \
	    echo "error: port $$port is already in use:"; \
	    (ss -ltnp 2>/dev/null | grep ":$$port " || lsof -i :$$port 2>/dev/null) | sed 's/^/  /'; \
	    echo "stop that process or pick another port, e.g. make serve-both ADDR=:9080 PY_PORT=9081"; \
	    exit 1; \
	  fi; \
	done
	@$(PYTHON) -c "import flask, waitress" 2>/dev/null || \
	  { echo 'error: Flask/Waitress missing; run: pip install -e "python[dev]"'; exit 1; }
	$(GO) build -o $(BIN)/serve ./go/cmd/serve
	@$(BIN)/serve -name $(MODEL) -addr $(ADDR) & go_pid=$$!; \
	  $(PYTHON) python/serve_keras.py --model $(KERAS_MODEL) --port $(PY_PORT) & py_pid=$$!; \
	  trap 'kill -TERM $$go_pid $$py_pid 2>/dev/null; wait' INT TERM EXIT; \
	  wait -n; echo "a server exited; stopping the other"

##@ Housekeeping
clean: ## Remove build outputs and tool caches (never data/, checkpoints/ or report/)
	rm -rf $(BIN) python/.pytest_cache python/.ruff_cache .ruff_cache
	find python -type d -name __pycache__ -prune -exec rm -rf {} +
	