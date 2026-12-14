#!/usr/bin/env bash
# Download FMA metadata (+ optionally fma_small audio) from the official host and verify checksums.
# Usage: bash scripts/download_data.sh [DATA_DIR] [--audio]
set -euo pipefail
DATA_DIR="${1:-data}"; AUDIO="${2:-}"
mkdir -p "$DATA_DIR"; cd "$DATA_DIR"
BASE=https://os.unil.cloud.switch.ch/fma
# Already downloaded the zips by hand? Put them in DATA_DIR and they are checked and used, not downloaded again.
get() {  # get NAME SHA1
  if [ -f "$1" ] && echo "$2  $1" | sha1sum -c --status -; then echo "$1: already here, checksum ok"; return; fi
  curl -fL -C - -o "$1" "$BASE/$1" || { rm -f "$1"; curl -fL -o "$1" "$BASE/$1"; }
  echo "$2  $1" | sha1sum -c -
}
if [ ! -d fma_metadata ]; then
  get fma_metadata.zip f0df49ffe5f2a6008d7dc83c6915b31835dfe733
  unzip -q fma_metadata.zip   # if unzip fails, use 7z x fma_metadata.zip
fi
if [ "$AUDIO" = "--audio" ] && [ ! -d fma_small ]; then
  get fma_small.zip ade154f733639d52e35e32f5593efe5be76c6d70   # 7.2 GiB
  unzip -q fma_small.zip
fi
ls -lh
