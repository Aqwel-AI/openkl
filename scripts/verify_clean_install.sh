#!/usr/bin/env bash
# Clean source/archive/wheel verification without checkout imports.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
exec "$PYTHON_BIN" "$REPO_DIR/scripts/verify_clean_install.py" "$@"
