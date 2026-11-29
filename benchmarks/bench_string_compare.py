"""Compare OpenKL and pandas string equality at scalar and Series scale.

Run from the repository root with ``PYTHONPATH=python``. Results are checked
against pandas before warmup and timing. The former Python-loop baseline
recreates the implementation replaced by OpenKL's native comparison path.
"""

import argparse
from hashlib import sha256
import importlib.metadata
import json
import platform
from pathlib import Path
import statistics
import time

import numpy as np


def measure(fn, repeats):
    fn()  # warmup
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return {"median_seconds": statistics.median(samples), "samples_seconds": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1_000_000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rows < 1 or args.repeats < 1:
        parser.error("rows and repeats must be positive")

    import openkl as okl
    import pandas as pd

    left = np.array([f"group_{i % 32}" for i in range(args.rows)], dtype=object)
    right = np.array([f"group_{(i * 7) % 32}" for i in range(args.rows)], dtype=object)
    left_values, right_values = left.tolist(), right.tolist()
    left_hash = sha256("\0".join(left_values).encode()).hexdigest()
    right_hash = sha256("\0".join(right_values).encode()).hexdigest()

    openkl_left = okl.Series(left_values, name="value")
    openkl_right = okl.Series(right_values, name="value")
    pandas_left, pandas_right = pd.Series(left), pd.Series(right)
    scalar = "group_7"
    cases = {
        "scalar-equal": {
            "openkl": lambda: openkl_left == scalar,
            "pandas": lambda: pandas_left == scalar,
            "python_loop_baseline": lambda: np.fromiter(
                (openkl_left._col.get_string(i) == scalar for i in range(args.rows)),
                dtype=bool, count=args.rows),
        },
        "series-equal": {
            "openkl": lambda: openkl_left == openkl_right,
            "pandas": lambda: pandas_left == pandas_right,
            "python_loop_baseline": lambda: np.fromiter(
                (openkl_left._col.get_string(i) == openkl_right._col.get_string(i)
                 for i in range(args.rows)), dtype=bool, count=args.rows),
        },
    }
    results = {}
    for operation, implementations in cases.items():
        expected = implementations["pandas"]().to_numpy(dtype=bool)
        for name, implementation in implementations.items():
            result = implementation()
            actual = result.to_numpy().astype(bool, copy=False) if name == "openkl" else np.asarray(result, dtype=bool)
            if not np.array_equal(actual, expected):
                raise SystemExit(f"{operation} result from {name} differs from pandas")
        results[operation] = {name: measure(fn, args.repeats)
                              for name, fn in implementations.items()}

    try:
        openkl_version = importlib.metadata.version("openkl")
    except importlib.metadata.PackageNotFoundError:
        openkl_version = getattr(okl, "__version__", "unknown")
    output = {
        "format_version": 1,
        "hardware": {"machine": platform.machine(), "processor": platform.processor(),
                     "platform": platform.platform()},
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "openkl": openkl_version},
        "workload": {"rows": args.rows, "categories": 32, "left_seed": 0,
                     "left_sha256": left_hash, "right_sha256": right_hash},
        "repeats": args.repeats, "correctness_checked_against": "pandas",
        "results": results,
    }
    for operation, timings in results.items():
        print(operation + ": " + ", ".join(
            f"{name}={value['median_seconds'] * 1000:.2f}ms"
            for name, value in timings.items()))
    if args.output:
        args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
        print(f"Saved benchmark evidence to {args.output}")


if __name__ == "__main__":
    main()
