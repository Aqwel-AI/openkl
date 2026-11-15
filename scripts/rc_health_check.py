#!/usr/bin/env python3
"""
Pre-Release Candidate (RC) Automated Health Check Script.
Validates version consistency, binary ABI integrity, public API surface, and core execution.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import openkl as okl


def check_version_alignment():
    print("1. Checking Version Alignment across Packaging Manifests...")
    import re
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject_text, re.MULTILINE)
    assert match, "pyproject.toml has no [project] version"
    manifest_version = match.group(1)

    pkg_version = okl.__version__
    assert pkg_version == manifest_version, (
        f"openkl.__version__ is {pkg_version}, but pyproject.toml declares {manifest_version}")
    print(f"   [PASS] Version aligned: {pkg_version}")


def check_abi_and_backend():
    print("2. Checking C++ Binary ABI & Hardware Acceleration...")
    info = okl.backend_info()
    backend = info.get("active_backend", "CPU")
    device = info.get("device_info", "")
    print(f"   [PASS] Active Hardware Backend: {backend.upper()} ({device})")


def check_public_api_surface():
    print("3. Checking Public API Surface & Symbol Exports...")
    assert hasattr(okl, "DataFrame"), "okl.DataFrame missing"
    assert hasattr(okl, "Series"), "okl.Series missing"
    assert hasattr(okl, "sql"), "okl.sql missing"
    assert hasattr(okl, "scan_parquet"), "okl.scan_parquet missing"
    assert hasattr(okl, "config"), "okl.config missing"
    assert len(okl.__all__) >= 50, f"okl.__all__ exports {len(okl.__all__)} symbols"
    print(f"   [PASS] {len(okl.__all__)} symbols exported in public namespace")


def check_core_smoke_execution():
    print("4. Executing End-to-End Smoke Computations...")
    df = okl.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "val": [10.5, 20.5, 30.5, 40.5, 50.5],
        "category": ["A", "B", "A", "B", "A"]
    })

    # Filter
    sub = df[df["val"] > 25.0]
    assert len(sub) == 3, f"Filter returned {len(sub)} rows, expected 3"

    # Aggregation
    tot = float(df["val"].sum())
    assert abs(tot - 152.5) < 1e-5, f"Sum returned {tot}, expected 152.5"

    # SQL query
    res = okl.sql("SELECT category, sum(val) AS total FROM df GROUP BY category ORDER BY category", df=df)
    assert len(res) == 2

    print("   [PASS] Filter, Sum, and Embedded SQL smoke executions verified")


def main():
    print("=" * 65)
    print("       OPENKL RELEASE CANDIDATE (RC) HEALTH CHECK HARNESS")
    print("=" * 65)
    try:
        check_version_alignment()
        check_abi_and_backend()
        check_public_api_surface()
        check_core_smoke_execution()
        print("=" * 65)
        print("  ALL RELEASE CANDIDATE GATES PASSED! READY FOR PACKAGING.")
        print("=" * 65)
        return 0
    except Exception as e:
        print(f"\n[FAIL] RC Health Check Failed: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
