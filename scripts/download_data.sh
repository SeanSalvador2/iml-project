#!/usr/bin/env bash
# Download FMA metadata (+ optionally fma_small audio) from the official host and verify checksums.
# Usage: bash scripts/download_data.sh [DATA_DIR] [--audio]
set -euo pipefail
DATA_DIR="${1:-data}"; AUDIO="${2:-}"
mkdir -p "$DATA_DIR"; cd "$DATA_DIR"
BASE=https://os.unil.cloud.switch.ch/fma
if [ ! -d fma_metadata ]; then
  curl -fL -C - -o fma_metadata.zip "$BASE/fma_metadata.zip"
  echo "f0df49ffe5f2a6008d7dc83c6915b31835dfe733  fma_metadata.zip" | sha1sum -c -
  unzip -q fma_metadata.zip   # if unzip fails, use 7z x fma_metadata.zip
fi
if [ "$AUDIO" = "--audio" ] && [ ! -d fma_small ]; then
  curl -fL -C - -o fma_small.zip "$BASE/fma_small.zip"      # 7.2 GiB
  echo "ade154f733639d52e35e32f5593efe5be76c6d70  fma_small.zip" | sha1sum -c -
  unzip -q fma_small.zip
fi
ls -lh
