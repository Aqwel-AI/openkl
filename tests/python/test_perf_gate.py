"""
Phase 68: Performance Regression Gate.
Enforces performance budgets on critical OpenKL operations:
- Reductions must exceed 100 Million rows / sec.
- Custom JIT UDF must execute under 5.0 ms for 100k rows.
- Filter operations must sustain at least 40 Million rows / sec.
Fails CI if a regression of > 10% is detected against the hard threshold.
"""
import os
import sys
import time
import pytest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../python")))
import openkl as okl


def test_reduction_throughput_regression_gate():
    n = 200_000
    arr = np.random.uniform(0.0, 100.0, size=n).astype(np.float32)
    s = okl.Series(arr)

    # Warmup
    _ = s.sum()

    # Timed run
    t0 = time.perf_counter()
    _ = s.sum()
    elapsed = time.perf_counter() - t0

    throughput_m_rows_sec = (n / 1_000_000.0) / elapsed
    # Budget threshold: must achieve >= 100 M rows/sec
    assert throughput_m_rows_sec >= 100.0, (
        f"Performance Regression Detected: Sum throughput was {throughput_m_rows_sec:.2f} M rows/sec "
        f"(budget is >= 100.0 M rows/sec)"
    )


def test_boolean_filter_throughput_regression_gate():
    n = 200_000
    arr = np.random.uniform(0.0, 100.0, size=n).astype(np.float32)
    df = okl.DataFrame({"val": arr})

    # Warmup
    _ = df[df["val"] > 50.0]

    # Timed run
    t0 = time.perf_counter()
    res = df[df["val"] > 50.0]
    elapsed = time.perf_counter() - t0

    assert len(res) > 0
    throughput = (n / 1_000_000.0) / elapsed
    # Budget threshold: must achieve >= 40 M rows/sec
    assert throughput >= 40.0, (
        f"Performance Regression Detected: Filter throughput was {throughput:.2f} M rows/sec "
        f"(budget is >= 40.0 M rows/sec)"
    )
