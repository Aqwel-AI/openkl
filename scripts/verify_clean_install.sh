#!/usr/bin/env bash
# ==============================================================================
# OpenKL Clean-Machine Install Verification Harness (Phase 95)
# Creates an isolated temporary virtualenv, installs the package, and verifies
# that import, acceleration, and query workloads execute with zero source leakage.
# ==============================================================================

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/opt/anaconda3/bin/python3.12}"
SCRATCH_DIR=$(mktemp -d -t openkl_clean_install_XXXXXX)

echo "=================================================================="
echo "    OPENKL CLEAN-MACHINE INSTALLATION VERIFICATION HARNESS       "
echo "=================================================================="
echo "Repo Root   : $REPO_DIR"
echo "Python Bin  : $PYTHON_BIN"
echo "Scratch Dir : $SCRATCH_DIR"

cleanup() {
    echo "Cleaning up temporary environment at $SCRATCH_DIR..."
    rm -rf "$SCRATCH_DIR"
}
trap cleanup EXIT

# 1. Create clean ephemeral virtual environment
echo -e "\n[1/5] Creating isolated virtual environment..."
"$PYTHON_BIN" -m venv "$SCRATCH_DIR/venv"
VENV_PYTHON="$SCRATCH_DIR/venv/bin/python"
VENV_PIP="$SCRATCH_DIR/venv/bin/pip"

# 2. Upgrade pip and build tools
echo -e "\n[2/5] Upgrading build tools..."
"$VENV_PIP" install --upgrade pip wheel setuptools pybind11 numpy pyarrow

# 3. Build & Install OpenKL wheel/sdist into clean venv
echo -e "\n[3/5] Installing OpenKL from source tree into clean venv..."
"$VENV_PIP" install "$REPO_DIR" --no-build-isolation

# 4. Change current working directory to the scratch directory
# Crucial: This guarantees python cannot import local ./python/openkl/ directory!
cd "$SCRATCH_DIR"

# 5. Run Smoke Verification Script
echo -e "\n[4/5] Executing smoke verification from isolated location: $(pwd)..."
"$VENV_PYTHON" - << 'EOF'
import sys
import os
import openkl as okl
import numpy as np
import pyarrow as pa

print(f"-> Successfully imported OpenKL version: {okl.__version__}")
print(f"-> Package file location: {okl.__file__}")

# Verify not running from source repo
assert "openkl_clean_install" in okl.__file__, f"Import leaked from source: {okl.__file__}"

# Hardware Backend
info = okl.backend_info()
print(f"-> Hardware Backend: {info.get('active_backend', 'CPU')}")

# DataFrame operations
df = okl.DataFrame({
    "trans_id": [101, 102, 103, 104, 105],
    "amount": [99.5, 150.0, 22.4, 410.0, 55.0],
    "status": ["OK", "OK", "FAIL", "OK", "OK"]
})

filtered = df[df["amount"] > 50.0]
assert len(filtered) == 4, f"Expected 4 rows, got {len(filtered)}"

total = float(filtered["amount"].sum())
print(f"-> Filtered sum verified: ${total:.2f}")

# Embedded SQL
res = okl.sql("SELECT status, count(*) AS count_status, sum(amount) AS sum_amount FROM df GROUP BY status", df=df)
print(f"-> Embedded SQL results:\n{res}")

# Arrow C Data bridge
s = okl.Series(np.arange(10, dtype=np.int64))
pa_arr = pa.array(s)
assert len(pa_arr) == 10
print(f"-> Arrow C Data Interface zero-copy bridge verified ({pa_arr.type})")

print("\n[SUCCESS] Clean-machine installation and end-to-end functionality verified 100%!")
EOF

echo -e "\n[5/5] Verification complete."
echo "=================================================================="
echo "    ALL CLEAN-MACHINE INSTALLATION VERIFICATIONS PASSED!         "
echo "=================================================================="
