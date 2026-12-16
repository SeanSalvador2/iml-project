#!/usr/bin/env bash
# Keep the original Bash entry point. Use the same checks on every operating system.
set -euo pipefail
exec python "$(dirname "$0")/download_data.py" "$@"
