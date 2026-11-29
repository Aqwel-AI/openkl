"""Compare OpenKL with pandas, Polars and DuckDB on common in-memory operations.

Run from the repository:

    PYTHONPATH=python python benchmarks/bench_vs_libraries.py --rows 10000000

Every library gets the same generated data (``k`` int64 with 100,000 distinct
keys, ``v`` float64) and must materialize its full result: DuckDB results are
converted to Arrow tables, because its ``.arrow()`` returns a lazy reader.
Input construction is not timed. Each cell is the median of ``--repeats`` runs
after one warmup. Libraries that are not installed are skipped.
"""

import argparse
from hashlib import sha256
import importlib.metadata
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


def measure_interleaved(functions, repeats, rotation=0):
    """Warm every implementation, then time them in rotating order."""
    for fn in functions.values():
        fn()
    samples = {name: [] for name in functions}
    names = list(functions)
    for iteration in range(repeats):
        offset = (iteration + rotation) % len(names)
        order = names[offset:] + names[:offset]
        for name in order:
            start = time.perf_counter()
            functions[name]()
            samples[name].append(time.perf_counter() - start)
    medians = {name: statistics.median(values) for name, values in samples.items()}
    return {name: (medians[name], samples[name]) for name in functions}


def sha256_file(path):
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_result(result, operation, pd):
    """Convert each backend's materialized result into the same pandas shape."""
    if isinstance(result, pd.Series):
        frame = result.rename(result.name or "value").reset_index()
    elif isinstance(result, pd.DataFrame):
        frame = result.reset_index(drop=True)
    elif hasattr(result, "to_pandas"):
        frame = result.to_pandas().reset_index(drop=True)
    elif hasattr(result, "to_dict") and result.__class__.__module__.startswith("polars"):
        frame = pd.DataFrame(result.to_dict(as_series=False))
    else:
        raise TypeError(f"Cannot normalize benchmark result {type(result).__name__}")
    if operation == "groupby-sum":
        key = next((name for name in frame.columns if str(name).lower() == "k"), frame.columns[0])
        value = next(name for name in frame.columns if name != key)
        frame = frame[[key, value]].rename(columns={key: "k", value: "v"}).sort_values("k").reset_index(drop=True)
    else:
        expected = {"sort": ["k", "v"], "join": ["k", "v", "w"],
                    "filter": ["k", "v"], "read_csv": ["k", "v"]}[operation]
        frame = frame[expected]
        if operation in {"join", "filter", "read_csv"}:
            frame = frame.sort_values(expected, kind="mergesort").reset_index(drop=True)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=10_000_000)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--openkl-device", choices=("cpu", "auto"), default="cpu",
                        help="OpenKL device; CPU is the comparable default")
    parser.add_argument("--output", type=Path, help="Write raw timings, environment, and input fingerprint as JSON")
    args = parser.parse_args()
    if args.rows < 1 or args.repeats < 1:
        parser.error("--rows and --repeats must be positive")

    import openkl as okl
    import pandas as pd

    rng = np.random.default_rng(args.seed)
    n = args.rows
    k = rng.integers(0, 100_000, n)
    v = rng.random(n)
    rk = np.arange(100_000)

    folder = tempfile.TemporaryDirectory(prefix="openkl-vs-")
    csv_path = os.path.join(folder.name, "data.csv")
    pd.DataFrame({"k": k, "v": v}).to_csv(csv_path, index=False)

    libraries = {}
    o, ro = (okl.DataFrame({"k": k, "v": v}, device=args.openkl_device),
             okl.DataFrame({"k": rk, "w": rk * 2.0}, device=args.openkl_device))
    libraries["openkl"] = {
        "groupby-sum": lambda: o.groupby("k").agg({"v": "sum"}),
        "sort": lambda: o.sort_values("v"),
        "join": lambda: o.merge(ro, on="k"),
        "filter": lambda: o[o["v"] > 0.5],
        "read_csv": lambda: okl.read_csv(csv_path, device=args.openkl_device),
    }
    p, rp = pd.DataFrame({"k": k, "v": v}), pd.DataFrame({"k": rk, "w": rk * 2.0})
    libraries["pandas"] = {
        "groupby-sum": lambda: p.groupby("k")["v"].sum(),
        "sort": lambda: p.sort_values("v"),
        "join": lambda: p.merge(rp, on="k"),
        "filter": lambda: p[p.v > 0.5],
        "read_csv": lambda: pd.read_csv(csv_path),
    }
    try:
        import polars as pl
        P, RP = pl.DataFrame({"k": k, "v": v}), pl.DataFrame({"k": rk, "w": rk * 2.0})
        libraries["polars"] = {
            "groupby-sum": lambda: P.group_by("k").agg(pl.col("v").sum()),
            "sort": lambda: P.sort("v"),
            "join": lambda: P.join(RP, on="k"),
            "filter": lambda: P.filter(pl.col("v") > 0.5),
            "read_csv": lambda: pl.read_csv(csv_path),
        }
    except ImportError:
        print("polars not installed; skipped", file=sys.stderr)
    try:
        import duckdb
        con = duckdb.connect()
        con.register("t", p)
        con.register("r", rp)

        def q(sql):
            result = con.execute(sql)
            return result.to_arrow_table() if hasattr(result, "to_arrow_table") else result.fetch_arrow_table()

        libraries["duckdb"] = {
            "groupby-sum": lambda: q("SELECT k, SUM(v) FROM t GROUP BY k"),
            "sort": lambda: q("SELECT * FROM t ORDER BY v"),
            "join": lambda: q("SELECT * FROM t JOIN r USING (k)"),
            "filter": lambda: q("SELECT * FROM t WHERE v > 0.5"),
            "read_csv": lambda: q(f"SELECT * FROM read_csv_auto('{csv_path}')"),
        }
    except ImportError:
        print("duckdb not installed; skipped", file=sys.stderr)

    names = list(libraries)
    print(f"{n:,} rows; median ms of {args.repeats} interleaved runs after warmup (lower is faster)")
    print(f"{'operation':12s}" + "".join(f"{name:>10s}" for name in names))
    benchmark = {"format_version": 2,
                 "hardware": {"machine": platform.machine(), "processor": platform.processor(),
                              "platform": platform.platform(), "logical_cpu_count": os.cpu_count()},
                 "software": {"python": platform.python_version(), "numpy": np.__version__,
                              "pandas": pd.__version__},
                 "workload": {"rows": n, "seed": args.seed, "distinct_group_keys": 100_000,
                              "join_right_rows": 100_000,
                              "key_dtype": "int64", "value_dtype": "float64",
                              "csv_sha256": sha256_file(csv_path)},
                 "measurement": {"warmups_per_implementation": 1,
                                 "repeats": args.repeats,
                                 "order": "interleaved, rotated by repeat",
                                 "input_construction_timed": False,
                                 "result_materialization_required": True,
                                 "openkl_device": args.openkl_device,
                                 "thread_policy": "library defaults; logical CPU count recorded"},
                 "correctness_checked_against": "pandas", "results": {}}
    try:
        benchmark["software"]["openkl"] = importlib.metadata.version("openkl")
    except importlib.metadata.PackageNotFoundError:
        benchmark["software"]["openkl"] = getattr(okl, "__version__", "unknown")
    for name in ("polars", "duckdb"):
        try:
            benchmark["software"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            benchmark["software"][name] = None
    for op in libraries["openkl"]:
        reference = normalize_result(libraries["pandas"][op](), op, pd)
        for name in names:
            candidate = normalize_result(libraries[name][op](), op, pd)
            try:
                pd.testing.assert_frame_equal(candidate, reference, check_dtype=False,
                                               check_exact=False, rtol=1e-11, atol=1e-12)
            except AssertionError as error:
                raise SystemExit(f"{name} result differs from pandas for {op}: {error}") from error
        measurements = measure_interleaved({name: libraries[name][op] for name in names},
                                            args.repeats, rotation=len(benchmark["results"]))
        benchmark["results"][op] = {name: {"median_seconds": values[0], "samples_seconds": values[1]}
                                    for name, values in measurements.items()}
        benchmark["results"][op]["openkl_speedup_vs_pandas"] = (
            measurements["pandas"][0] / measurements["openkl"][0]
        )
        print(f"{op:12s}" + "".join(f"{measurements[name][0] * 1000:10.3f}" for name in names), flush=True)
    if args.output is not None:
        args.output.write_text(json.dumps(benchmark, indent=2) + "\n", encoding="utf-8")
        print(f"Saved benchmark evidence to {args.output}")
    folder.cleanup()


if __name__ == "__main__":
    main()
