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
import os
import sys
import tempfile
import time

import numpy as np


def median_seconds(fn, repeats):
    fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return sorted(samples)[len(samples) // 2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=10_000_000)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    import openkl as okl
    import pandas as pd

    rng = np.random.default_rng(0)
    n = args.rows
    k = rng.integers(0, 100_000, n)
    v = rng.random(n)
    rk = np.arange(100_000)

    folder = tempfile.mkdtemp(prefix="openkl-vs-")
    csv_path = os.path.join(folder, "data.csv")
    pd.DataFrame({"k": k, "v": v}).to_csv(csv_path, index=False)

    libraries = {}
    o, ro = okl.DataFrame({"k": k, "v": v}), okl.DataFrame({"k": rk, "w": rk * 2.0})
    libraries["openkl"] = {
        "groupby-sum": lambda: o.groupby("k").agg({"v": "sum"}),
        "sort": lambda: o.sort_values("v"),
        "join": lambda: o.merge(ro, on="k"),
        "filter": lambda: o[o["v"] > 0.5],
        "read_csv": lambda: okl.read_csv(csv_path),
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
    print(f"{n:,} rows; median seconds of {args.repeats} runs (lower is faster)")
    print(f"{'operation':12s}" + "".join(f"{name:>10s}" for name in names))
    for op in libraries["openkl"]:
        cells = [median_seconds(libraries[name][op], args.repeats) for name in names]
        print(f"{op:12s}" + "".join(f"{cell:10.3f}" for cell in cells), flush=True)
    os.remove(csv_path)
    os.rmdir(folder)


if __name__ == "__main__":
    main()
