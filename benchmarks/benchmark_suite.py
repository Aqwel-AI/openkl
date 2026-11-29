"""
OpenKL High-Performance Benchmark Suite vs Pandas & Polars.

Compares OpenKL (Metal GPU / SIMD CPU / JIT) against Pandas and Polars
across key analytics operations:
- Vectorized Boolean Filtering
- Statistical Reductions (sum, mean, std)
- GroupBy Aggregation (split-apply-combine)
- Relational Hash Join (inner join on keys)
- Custom Row UDFs / Expressions (JIT vs dynamic apply)
- Multi-device Parallel Reductions
"""

import time
import argparse
import json
from typing import Dict, Any, List
import numpy as np
import pandas as pd
import polars as pl
import openkl as okl


def generate_benchmark_data(num_rows: int):
    """Generate deterministic synthetic datasets for benchmarking."""
    np.random.seed(42)
    a_data = np.random.uniform(0.0, 100.0, size=num_rows).astype(np.float32)
    b_data = np.random.uniform(0.0, 100.0, size=num_rows).astype(np.float32)
    cat_keys = [f"cat_{i % 50}" for i in range(num_rows)]
    id_keys = np.arange(num_rows, dtype=np.int64)

    # 1. OpenKL DataFrame
    okl_df = okl.DataFrame({
        "id": id_keys,
        "a": a_data,
        "b": b_data,
        "category": cat_keys
    })

    # 2. Pandas DataFrame
    pd_df = pd.DataFrame({
        "id": id_keys,
        "a": a_data,
        "b": b_data,
        "category": cat_keys
    })

    # 3. Polars DataFrame
    pl_df = pl.DataFrame({
        "id": id_keys,
        "a": a_data,
        "b": b_data,
        "category": cat_keys
    })

    # Secondary lookup table for joins (50% key overlap)
    lookup_size = num_rows // 2
    lookup_ids = np.arange(0, num_rows, 2, dtype=np.int64)
    lookup_vals = np.random.uniform(10.0, 500.0, size=len(lookup_ids)).astype(np.float32)

    okl_lookup = okl.DataFrame({"id": lookup_ids, "lookup_val": lookup_vals})
    pd_lookup = pd.DataFrame({"id": lookup_ids, "lookup_val": lookup_vals})
    pl_lookup = pl.DataFrame({"id": lookup_ids, "lookup_val": lookup_vals})

    return {
        "okl": (okl_df, okl_lookup),
        "pd": (pd_df, pd_lookup),
        "pl": (pl_df, pl_lookup),
        "rows": num_rows
    }


def benchmark_operation(func, warmup=1, runs=3):
    """Measure the minimum runtime across multiple executions with warmup."""
    for _ in range(warmup):
        _ = func()
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        res = func()
        elapsed = (time.perf_counter() - start) * 1000.0  # in ms
        times.append(elapsed)
    return min(times)


def run_benchmarks(num_rows: int = 500_000, runs: int = 3) -> Dict[str, Any]:
    """Execute complete benchmark suite and return comparison metrics."""
    data = generate_benchmark_data(num_rows)
    okl_df, okl_lookup = data["okl"]
    pd_df, pd_lookup = data["pd"]
    pl_df, pl_lookup = data["pl"]

    results = []

    # ---------------------------------------------------------
    # 1. Vectorized Boolean Filter: (a > 50.0) & (b < 50.0)
    # ---------------------------------------------------------
    t_okl = benchmark_operation(lambda: okl_df.filter((okl_df["a"] > 50.0) & (okl_df["b"] < 50.0)), runs=runs)
    t_pd = benchmark_operation(lambda: pd_df[(pd_df["a"] > 50.0) & (pd_df["b"] < 50.0)], runs=runs)
    t_pl = benchmark_operation(lambda: pl_df.filter((pl.col("a") > 50.0) & (pl.col("b") < 50.0)), runs=runs)

    results.append({
        "task": "Vectorized Boolean Filter",
        "openkl_ms": t_okl,
        "pandas_ms": t_pd,
        "polars_ms": t_pl,
        "speedup_vs_pd": t_pd / max(t_okl, 1e-4),
        "speedup_vs_pl": t_pl / max(t_okl, 1e-4),
    })

    # ---------------------------------------------------------
    # 2. Reductions: sum('a') + mean('b')
    # ---------------------------------------------------------
    def okl_reduce():
        return okl_df["a"].sum() + okl_df["b"].mean()

    def pd_reduce():
        return pd_df["a"].sum() + pd_df["b"].mean()

    def pl_reduce():
        return pl_df.select([pl.col("a").sum(), pl.col("b").mean()]).row(0)

    t_okl = benchmark_operation(okl_reduce, runs=runs)
    t_pd = benchmark_operation(pd_reduce, runs=runs)
    t_pl = benchmark_operation(pl_reduce, runs=runs)

    results.append({
        "task": "Reductions (Sum + Mean)",
        "openkl_ms": t_okl,
        "pandas_ms": t_pd,
        "polars_ms": t_pl,
        "speedup_vs_pd": t_pd / max(t_okl, 1e-4),
        "speedup_vs_pl": t_pl / max(t_okl, 1e-4),
    })

    # ---------------------------------------------------------
    # 3. GroupBy Aggregation: groupby('category').mean('a')
    # ---------------------------------------------------------
    t_okl = benchmark_operation(lambda: okl_df.groupby("category")["a"].mean(), runs=runs)
    t_pd = benchmark_operation(lambda: pd_df.groupby("category", observed=False)["a"].mean(), runs=runs)
    t_pl = benchmark_operation(lambda: pl_df.group_by("category").agg(pl.col("a").mean()), runs=runs)

    results.append({
        "task": "GroupBy Aggregation",
        "openkl_ms": t_okl,
        "pandas_ms": t_pd,
        "polars_ms": t_pl,
        "speedup_vs_pd": t_pd / max(t_okl, 1e-4),
        "speedup_vs_pl": t_pl / max(t_okl, 1e-4),
    })

    # ---------------------------------------------------------
    # 4. Hash Join: df.merge(lookup, on='id', how='inner')
    # ---------------------------------------------------------
    t_okl = benchmark_operation(lambda: okl_df.merge(okl_lookup, on="id", how="inner"), runs=runs)
    t_pd = benchmark_operation(lambda: pd_df.merge(pd_lookup, on="id", how="inner"), runs=runs)
    t_pl = benchmark_operation(lambda: pl_df.join(pl_lookup, on="id", how="inner"), runs=runs)

    results.append({
        "task": "Relational Hash Join",
        "openkl_ms": t_okl,
        "pandas_ms": t_pd,
        "polars_ms": t_pl,
        "speedup_vs_pd": t_pd / max(t_okl, 1e-4),
        "speedup_vs_pl": t_pl / max(t_okl, 1e-4),
    })

    # ---------------------------------------------------------
    # 5. Row-wise Custom Function / JIT Expression
    # ---------------------------------------------------------
    # Sample smaller subset if rows >= 1M for Pandas apply to prevent timeout
    sample_size = min(num_rows, 100_000)
    sub_okl = okl_df.head(sample_size)
    sub_pd = pd_df.head(sample_size)
    sub_pl = pl_df.head(sample_size)

    t_okl = benchmark_operation(lambda: sub_okl.apply("c0 * 2.0f + c1", columns=["a", "b"], engine="auto"), runs=runs)
    t_pd = benchmark_operation(lambda: sub_pd.apply(lambda r: r["a"] * 2.0 + r["b"], axis=1), runs=1)
    t_pl = benchmark_operation(lambda: sub_pl.select(pl.col("a") * 2.0 + pl.col("b")), runs=runs)

    results.append({
        "task": f"Row UDF / JIT ({sample_size//1000}k rows)",
        "openkl_ms": t_okl,
        "pandas_ms": t_pd,
        "polars_ms": t_pl,
        "speedup_vs_pd": t_pd / max(t_okl, 1e-4),
        "speedup_vs_pl": t_pl / max(t_okl, 1e-4),
    })

    # ---------------------------------------------------------
    # 6. Multi-Device Parallel Reduction
    # ---------------------------------------------------------
    t_single = benchmark_operation(lambda: okl_df["a"].sum(), runs=runs)
    t_multi = benchmark_operation(lambda: okl_df["a"].multi_gpu_sum(num_devices=2), runs=runs)

    results.append({
        "task": "Multi-GPU Stream Parallelism",
        "openkl_ms": t_multi,
        "pandas_ms": t_single, # Baseline single-device
        "polars_ms": t_single,
        "speedup_vs_pd": t_single / max(t_multi, 1e-4),
        "speedup_vs_pl": t_single / max(t_multi, 1e-4),
    })

    # Calculate throughput (Million rows / second)
    for r in results:
        ms = r["openkl_ms"]
        r["throughput_m_rows_sec"] = (num_rows / 1_000_000.0) / (ms / 1000.0) if ms > 0 else 0.0

    return {
        "num_rows": num_rows,
        "results": results
    }


def format_markdown_table(benchmark_output: Dict[str, Any]) -> str:
    """Render benchmark metrics as a clean GitHub-flavored markdown table."""
    rows = benchmark_output["num_rows"]
    results = benchmark_output["results"]

    lines = [
        f"### OpenKL Benchmark Results ({rows:,} rows)",
        "",
        "| Operation / Workload | OpenKL (ms) | Pandas (ms) | Polars (ms) | Speedup vs Pandas | Speedup vs Polars | Throughput (M rows/s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
    ]

    for r in results:
        task = r["task"]
        okl_ms = f"{r['openkl_ms']:.2f}"
        pd_ms = f"{r['pandas_ms']:.2f}"
        pl_ms = f"{r['polars_ms']:.2f}"
        vs_pd = f"**{r['speedup_vs_pd']:.1f}x**"
        vs_pl = f"**{r['speedup_vs_pl']:.1f}x**"
        tp = f"{r['throughput_m_rows_sec']:.2f}"
        lines.append(f"| {task} | {okl_ms} | {pd_ms} | {pl_ms} | {vs_pd} | {vs_pl} | {tp} |")

    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run OpenKL Benchmark Suite vs Pandas & Polars")
    parser.add_argument("--rows", type=int, default=500_000, help="Number of rows to benchmark")
    parser.add_argument("--runs", type=int, default=3, help="Number of benchmark repetitions")
    parser.add_argument("--json", action="store_true", help="Output results in JSON format")
    args = parser.parse_args()

    print(f"Executing OpenKL Benchmark Suite with {args.rows:,} rows (Metal GPU / SIMD Engine)...")
    res = run_benchmarks(num_rows=args.rows, runs=args.runs)
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print("\n" + format_markdown_table(res))
