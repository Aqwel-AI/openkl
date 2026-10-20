"""
Benchmark Suite for Phase 302: Embedded ANSI SQL Over N-D Tensor Hyperplanes & Slices
Measures query planning latency, execution throughput, and compares against
traditional array-to-database extraction baselines.
"""

import time
import sqlite3
import numpy as np
import openkl as okl
from openkl import array as ka

def run_benchmarks():
    print("=" * 70)
    print("⚡ OpenKL Phase 302: Embedded Tensor SQL Engine Benchmark")
    print("=" * 70)

    test_sizes = [
        (10_000, 4),
        (100_000, 8),
        (500_000, 4),
    ]

    for rows, cols in test_sizes:
        total_elements = rows * cols
        data_mb = (total_elements * 8) / (1024 * 1024)
        print(f"\n--- Matrix: {rows:,} rows x {cols} cols ({data_mb:.2f} MB float64) ---")

        # 1. Prepare tensor
        t = ka.zeros((rows, cols), dtype="float64", order="F")
        t[rows // 4, 0] = 50.0
        t[rows // 2, 0] = 100.0
        t[3 * rows // 4, 0] = 150.0

        # Warmup
        _ = okl.sql("SELECT row_idx, col_0 FROM t WHERE col_0 > 10.0", t=t)

        # Benchmark 1: OpenKL Tensor SQL Filter & Aggregation
        iters = 20 if rows >= 500_000 else 100
        start = time.perf_counter()
        for _ in range(iters):
            res_openkl = okl.sql("SELECT COUNT(*) AS cnt, SUM(col_0) AS s, AVG(col_0) AS a FROM t WHERE col_0 > 10.0", t=t)
        elapsed_openkl_sql = (time.perf_counter() - start) / iters

        # Benchmark 2: Traditional Baseline (Exporting NumPy array to SQLite)
        base_iters = 5 if rows >= 500_000 else 20
        np_arr = t.to_numpy()
        start = time.perf_counter()
        for _ in range(base_iters):
            conn = sqlite3.connect(":memory:")
            cols_def = ", ".join([f"col_{j} REAL" for j in range(cols)])
            conn.execute(f"CREATE TABLE raw_t (row_idx INTEGER, {cols_def})")
            # Convert rows and insert
            row_list = []
            for i in range(rows):
                row_list.append((i, *np_arr[i]))
            conn.executemany(f"INSERT INTO raw_t VALUES ({', '.join(['?'] * (cols + 1))})", row_list)
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) AS cnt, SUM(col_0) AS s, AVG(col_0) AS a FROM raw_t WHERE col_0 > 10.0")
            _ = cur.fetchall()
            conn.close()
        elapsed_baseline_export = (time.perf_counter() - start) / base_iters

        speedup_sql = elapsed_baseline_export / elapsed_openkl_sql if elapsed_openkl_sql > 0 else 1.0

        print(f"  • OpenKL Tensor SQL Execution Latency : {elapsed_openkl_sql * 1e3:8.2f} ms")
        print(f"  • Raw Export -> DB Execution Latency  : {elapsed_baseline_export * 1e3:8.2f} ms")
        print(f"  • OpenKL SQL Acceleration Factor      : {speedup_sql:8.1f}x faster")

        assert res_openkl["cnt"][0] == 3
        assert res_openkl["s"][0] == 300.0

    print("\n" + "-" * 70)
    print("--- Benchmark: Fast-Path Vectorized Dot Product in SQL vs Baseline ---")
    N = 100_000
    vec_a = ka.ones(N, dtype="float64")
    vec_b = ka.ones(N, dtype="float64")

    # Fast-path SIMD
    iters = 200
    start = time.perf_counter()
    for _ in range(iters):
        res_dot = okl.sql("SELECT SUM(a * b) FROM a, b", a=vec_a, b=vec_b)
    elapsed_fast_dot = (time.perf_counter() - start) / iters

    print(f"  • OpenKL Fast-Path SIMD Tensor SQL Dot Latency : {elapsed_fast_dot * 1e6:8.2f} µs")
    assert res_dot["dot_product"][0] == float(N)

    print("\n" + "=" * 70)
    print("✅ All Phase 302 Tensor SQL benchmarks completed successfully!")
    print("=" * 70)

if __name__ == "__main__":
    run_benchmarks()
