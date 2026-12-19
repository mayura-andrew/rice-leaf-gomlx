#!/usr/bin/env bash
# End-to-end dataset bootstrap:
#   1. Gets the OUSL Rice Leaf Disease archive (uses data/rice_leaf_dataset.zip
#      if present, otherwise downloads it from Google Drive via gdown)
#   2. Extracts it into data/raw/rice_data_set/<class>/
#   3. Audits dataset integrity (go run ./go/cmd/inspect)
#   4. Runs bilateral filtering, SSIM/PSNR gating, and 70/15/15 splits (go run ./go/cmd/prepare)
#
# Usage:
#   ./scripts/setup_data.sh                   # Full download + extract + preprocess
#   ./scripts/setup_data.sh --skip-preprocess # Download & extract only
#   ./scripts/setup_data.sh --force           # Re-extract and regenerate data/splits

set -euo pipefail

DRIVE_FILE_ID="1D56Bv7RiyxFk_IosUo_70V2z8rIPk2JS"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW_DIR="${REPO_ROOT}/data/raw"
DATASET_DIR="${RAW_DIR}/rice_data_set"
LOCAL_ARCHIVE="${REPO_ROOT}/data/rice_leaf_dataset.zip"   # kept (never deleted)
DOWNLOAD_ARCHIVE="${RAW_DIR}/rice_leaf_dataset.zip"        # temporary download
SPLITS_DIR="${REPO_ROOT}/data/splits"

SKIP_PREPROCESS=false
FORCE=false

for arg in "$@"; do
  case "$arg" in
    --skip-preprocess) SKIP_PREPROCESS=true ;;
    --force)           FORCE=true ;;
    -h|--help)
      sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (use --help for usage)" >&2
      exit 1
      ;;
  esac
done

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Error: required command '$1' not found in PATH." >&2
    exit 1
  fi
}

has_images() {
  [[ -d "$1" ]] && [[ -n "$(find "$1" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) -print -quit)" ]]
}

download_with_gdown() {
  local file_id="$1"
  local output="$2"
  # URL form works across gdown versions (`--id` was removed in gdown 5).
  local url="https://drive.google.com/uc?id=${file_id}"

  if command -v gdown >/dev/null 2>&1; then
    gdown "$url" -O "$output"
    return
  fi

  # Isolated temp venv avoids PEP 668 system-Python errors (e.g., Arch/CachyOS, Ubuntu 24.04+)
  require_cmd python3
  local tmp_venv
  tmp_venv="$(mktemp -d "${TMPDIR:-/tmp}/gdown-venv.XXXXXX")"
  trap 'rm -rf "$tmp_venv"; trap - RETURN' RETURN

  echo "Installing gdown in a temporary virtual environment..."
  python3 -m venv "$tmp_venv"
  "$tmp_venv/bin/pip" install --quiet --upgrade gdown
  "$tmp_venv/bin/gdown" "$url" -O "$output"
}

# Extracts $1 into DATASET_DIR. The archive wraps the class folders in a
# top-level directory ("A Rice Leaf Disease Image Dataset for Multi-Class/"),
# which is renamed to rice_data_set, the path go/cmd/prepare expects.
extract_archive() {
  local archive="$1"
  local tmp_dir
  tmp_dir="$(mktemp -d "${RAW_DIR}/.extract.XXXXXX")"
  unzip -q "$archive" -d "$tmp_dir"

  local entries=("$tmp_dir"/*)
  local src="$tmp_dir"
  if [[ ${#entries[@]} -eq 1 && -d "${entries[0]}" ]]; then
    src="${entries[0]}"
  fi

  rm -rf "$DATASET_DIR"
  mv "$src" "$DATASET_DIR"
  rm -rf "$tmp_dir"
}

cd "$REPO_ROOT"
mkdir -p "$RAW_DIR"

echo "==> [1/4] Checking raw dataset archive..."
ARCHIVE=""
if [[ "$FORCE" == false ]] && has_images "$DATASET_DIR"; then
  echo "Raw dataset already present at ${DATASET_DIR} (pass --force to re-extract)."
elif [[ -f "$LOCAL_ARCHIVE" ]]; then
  echo "Using local archive ${LOCAL_ARCHIVE}."
  ARCHIVE="$LOCAL_ARCHIVE"
else
  echo "Downloading dataset from Google Drive (ID: ${DRIVE_FILE_ID})..."
  download_with_gdown "$DRIVE_FILE_ID" "$DOWNLOAD_ARCHIVE"
  ARCHIVE="$DOWNLOAD_ARCHIVE"
fi

echo "==> [2/4] Extracting archive..."
if [[ -n "$ARCHIVE" ]]; then
  require_cmd unzip
  extract_archive "$ARCHIVE"
  [[ "$ARCHIVE" == "$DOWNLOAD_ARCHIVE" ]] && rm -f "$DOWNLOAD_ARCHIVE"
  has_images "$DATASET_DIR" || { echo "Error: no images found in ${DATASET_DIR} after extraction" >&2; exit 1; }
  echo "Extracted into ${DATASET_DIR}"
else
  echo "Skipping extraction."
fi

if [[ "$SKIP_PREPROCESS" == true ]]; then
  echo "Done (--skip-preprocess set)."
  exit 0
fi

require_cmd go

echo "==> [3/4] Auditing dataset (go/cmd/inspect)..."
go run ./go/cmd/inspect -root "$DATASET_DIR"

echo "==> [4/4] Preprocessing & stratified 70/15/15 split (go/cmd/prepare)..."
if [[ ! -f "${SPLITS_DIR}/train.csv" ]]; then
  go run ./go/cmd/prepare -raw "$DATASET_DIR"
elif [[ "$FORCE" == true ]]; then
  # Seed 42 makes this reproduce the same splits for the same images, but
  # trained checkpoints depend on them, so this is opt-in only.
  echo "Regenerating existing splits (--force)."
  go run ./go/cmd/prepare -raw "$DATASET_DIR" -force
else
  echo "Preprocessed splits already exist at ${SPLITS_DIR}/ (pass --force to regenerate)."
fi

echo ""
echo "Dataset ready!"
echo "  Train GoMLX : make train-go    (new checkpoint dir; rice_cnn_v2 untouched)"
echo "  Train Keras : make train-py    (CPU by default)"
echo "  Launch UI   : make serve"
