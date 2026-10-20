"""
Benchmark Suite for Phase 301: Zero-Copy Tabular <-> Tensor Bridge
Measures conversion latency and memory allocations across varying matrix sizes
and compares with copying baseline.
"""

import time
import os
import openkl as okl
from openkl import array as ka

def run_benchmarks():
    print("=" * 70)
    print("⚡ OpenKL Phase 301: Zero-Copy Tabular <-> Tensor Bridge Benchmark")
    print("=" * 70)

    test_shapes = [
        (10_000, 8),
        (100_000, 16),
        (1_000_000, 8),
        (5_000_000, 4),
    ]

    for rows, cols in test_shapes:
        col_names = [f"feat_{i}" for i in range(cols)]
        total_elements = rows * cols
        data_mb = (total_elements * 8) / (1024 * 1024)

        print(f"\n--- Matrix: {rows:,} rows x {cols} cols ({data_mb:.2f} MB float64) ---")

        # 1. Allocate Fortran tensor
        t = ka.zeros((rows, cols), dtype="float64", order="F")

        # Warmup
        df = t.to_dataframe_view(col_names)
        t_view = df.to_tensor_view()

        # Benchmark: Tensor -> DataFrame View
        iters = 500
        start = time.perf_counter()
        for _ in range(iters):
            df_view = t.to_dataframe_view(col_names)
        elapsed_tensor_to_df = (time.perf_counter() - start) / iters

        # Benchmark: DataFrame View -> Tensor View
        start = time.perf_counter()
        for _ in range(iters):
            t_back = df_view.to_tensor_view()
        elapsed_df_to_tensor = (time.perf_counter() - start) / iters

        # Benchmark: Non-zero copy fallback (copy=True)
        copy_iters = 5 if rows >= 1_000_000 else 50
        start = time.perf_counter()
        for _ in range(copy_iters):
            t_copied = df_view.to_tensor(copy=True)
        elapsed_copy = (time.perf_counter() - start) / copy_iters

        speedup = elapsed_copy / elapsed_df_to_tensor if elapsed_df_to_tensor > 0 else 0.0

        print(f"  • Tensor -> DataFrame View Latency : {elapsed_tensor_to_df * 1e6:8.2f} µs (0 bytes copied)")
        print(f"  • DataFrame -> Tensor View Latency : {elapsed_df_to_tensor * 1e6:8.2f} µs (0 bytes copied)")
        print(f"  • Copying Baseline Latency         : {elapsed_copy * 1e3:8.2f} ms ({data_mb:.2f} MB copied)")
        print(f"  • Zero-Copy Speedup Factor         : {speedup:8.1f}x faster than copy")
        assert df_view.data_ptr == t.data_ptr
        assert t_back.data_ptr == t.data_ptr

    print("\n" + "=" * 70)
    print("✅ All Phase 301 benchmarks completed successfully!")
    print("=" * 70)

if __name__ == "__main__":
    run_benchmarks()
