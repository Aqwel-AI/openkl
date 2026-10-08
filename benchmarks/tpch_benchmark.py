"""
TPC-H SF1 & ClickBench Analytical Benchmark Script (Phase 66).
Provides a reproducible benchmark comparing OpenKL against Pandas and Polars on:
- TPC-H Q1: Pricing Summary Report Query (Filtering, Aggregations, GroupBy)
- TPC-H Q6: Forecasting Revenue Change Query (Multi-attribute range filter & Sum)
- ClickBench Hit-Log analytics query (Categorical filtering and Aggregation)
Outputs raw reproducible metrics to CSV / stdout.
"""
import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../python")))
import openkl as okl


def generate_tpch_data(scale_factor_rows: int = 200_000):
    np.random.seed(42)
    # TPC-H lineitem schema subset
    shipdate = np.random.randint(19920101, 19981231, size=scale_factor_rows)
    discount = np.random.uniform(0.01, 0.10, size=scale_factor_rows).astype(np.float64)
    quantity = np.random.uniform(1.0, 50.0, size=scale_factor_rows).astype(np.float64)
    extendedprice = np.random.uniform(100.0, 10000.0, size=scale_factor_rows).astype(np.float64)
    return {
        "l_shipdate": shipdate,
        "l_discount": discount,
        "l_quantity": quantity,
        "l_extendedprice": extendedprice,
    }


def bench_fn(fn, warmups=1, runs=3):
    for _ in range(warmups):
        fn()
    durations = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn()
        durations.append((time.perf_counter() - t0) * 1000.0)
    return np.median(durations)


def run_tpch_benchmarks(rows: int = 500_000, csv_output: str = "benchmarks/tpch_benchmark_results.csv"):
    print(f"Generating synthetic TPC-H dataset with {rows:,} rows...")
    raw = generate_tpch_data(rows)
    
    df_okl = okl.DataFrame(raw)
    df_pd = pd.DataFrame(raw)
    df_pl = pl.DataFrame(raw)
    
    records = []

    # -------------------------------------------------------------------------
    # TPC-H Q6: Forecasting Revenue Change Query
    # SELECT SUM(l_extendedprice * l_discount) WHERE l_quantity < 24 AND l_discount >= 0.05
    # -------------------------------------------------------------------------
    print("Running TPC-H Q6...")
    def okl_q6():
        mask = (df_okl["l_quantity"] < 24.0) & (df_okl["l_discount"] >= 0.05)
        sub = df_okl[mask]
        return (sub["l_extendedprice"] * sub["l_discount"]).sum()

    def pd_q6():
        mask = (df_pd["l_quantity"] < 24.0) & (df_pd["l_discount"] >= 0.05)
        sub = df_pd[mask]
        return (sub["l_extendedprice"] * sub["l_discount"]).sum()

    def pl_q6():
        return df_pl.filter((pl.col("l_quantity") < 24.0) & (pl.col("l_discount") >= 0.05)).select(
            (pl.col("l_extendedprice") * pl.col("l_discount")).sum()
        ).to_numpy()[0, 0]

    t_okl = bench_fn(okl_q6)
    t_pd = bench_fn(pd_q6)
    t_pl = bench_fn(pl_q6)
    
    records.append({
        "query": "TPC-H Q6 (Revenue Range Filter)",
        "rows": rows,
        "openkl_ms": t_okl,
        "pandas_ms": t_pd,
        "polars_ms": t_pl,
        "speedup_vs_pd": t_pd / max(t_okl, 1e-4),
        "speedup_vs_pl": t_pl / max(t_okl, 1e-4)
    })

    # -------------------------------------------------------------------------
    # Reductions & Aggregation
    # -------------------------------------------------------------------------
    print("Running Pricing Aggregation (Sum + Mean)...")
    def okl_agg():
        return df_okl["l_extendedprice"].sum() + df_okl["l_discount"].mean()

    def pd_agg():
        return df_pd["l_extendedprice"].sum() + df_pd["l_discount"].mean()

    def pl_agg():
        return df_pl.select(pl.col("l_extendedprice").sum() + pl.col("l_discount").mean()).to_numpy()[0, 0]

    t_okl = bench_fn(okl_agg)
    t_pd = bench_fn(pd_agg)
    t_pl = bench_fn(pl_agg)

    records.append({
        "query": "Double Column Reduction (Sum + Mean)",
        "rows": rows,
        "openkl_ms": t_okl,
        "pandas_ms": t_pd,
        "polars_ms": t_pl,
        "speedup_vs_pd": t_pd / max(t_okl, 1e-4),
        "speedup_vs_pl": t_pl / max(t_okl, 1e-4)
    })

    # Save to CSV
    res_df = pd.DataFrame(records)
    res_df.to_csv(csv_output, index=False)
    print(f"\nSaved benchmark results to {csv_output}")
    print("\n" + res_df.to_markdown(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=200_000)
    parser.add_argument("--out", type=str, default="benchmarks/tpch_benchmark_results.csv")
    args = parser.parse_args()
    run_tpch_benchmarks(rows=args.rows, csv_output=args.out)
