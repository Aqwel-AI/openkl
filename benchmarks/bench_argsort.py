"""Compare stable row-index sorting for OpenKL, pandas/NumPy, and Polars.

Run from the repository root:

    PYTHONPATH=python python benchmarks/bench_argsort.py --rows 5000000 --repeats 5 \
        --output benchmarks/results/argsort-5m.json

Input creation and correctness checks are outside timed samples. The generated
float values are unique with overwhelming probability, so all libraries must
return the same row permutation.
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


def measure_interleaved(functions, repeats):
    for fn in functions.values():
        fn()
    names = list(functions)
    samples = {name: [] for name in names}
    for iteration in range(repeats):
        offset = iteration % len(names)
        order = names[offset:] + names[:offset]
        for name in order:
            start = time.perf_counter()
            result = functions[name]()
            samples[name].append(time.perf_counter() - start)
            del result
    return {name: {"median_seconds": statistics.median(values),
                   "samples_seconds": values}
            for name, values in samples.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=5_000_000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.rows, args.repeats) < 1:
        parser.error("--rows and --repeats must be positive")

    import openkl as okl
    import pandas as pd
    import polars as pl

    values = np.random.default_rng(args.seed).random(args.rows)
    openkl_frame = okl.DataFrame({"value": values}, device="cpu")
    pandas_values = pd.Series(values, name="value")
    polars_values = pl.Series("value", values)
    functions = {
        "openkl": lambda: openkl_frame.argsort("value"),
        "pandas": lambda: pandas_values.argsort(kind="stable").to_numpy(),
        "numpy": lambda: np.argsort(values, kind="stable"),
        "polars": lambda: polars_values.arg_sort().to_numpy(),
    }

    expected = functions["numpy"]()
    for name, fn in functions.items():
        result = np.asarray(fn(), dtype=np.uint64)
        if not np.array_equal(result, expected):
            raise SystemExit(f"{name} argsort indices differ from stable NumPy order")

    try:
        openkl_version = importlib.metadata.version("openkl")
    except importlib.metadata.PackageNotFoundError:
        openkl_version = getattr(okl, "__version__", "unknown")
    report = {
        "format_version": 1,
        "hardware": {"machine": platform.machine(), "processor": platform.processor(),
                     "platform": platform.platform()},
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "openkl": openkl_version, "pandas": pd.__version__,
                     "polars": pl.__version__},
        "workload": {"rows": args.rows, "seed": args.seed,
                     "value_dtype": str(values.dtype),
                     "values_sha256": sha256(values.tobytes()).hexdigest()},
        "measurement": {"repeats": args.repeats, "warmups_per_library": 1,
                        "order": "interleaved and rotated", "device": "OpenKL CPU",
                        "input_construction_timed": False},
        "correctness_checked_against": "stable NumPy argsort",
        "results": measure_interleaved(functions, args.repeats),
    }
    pandas_ms = report["results"]["pandas"]["median_seconds"] * 1000
    for name, result in report["results"].items():
        ms = result["median_seconds"] * 1000
        print(f"{name:8s} {ms:9.3f} ms" +
              (f"  ({pandas_ms / ms:.2f}x pandas)" if name == "openkl" else ""))
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved benchmark evidence to {args.output}")


if __name__ == "__main__":
    main()
