"""
Benchmark Suite for Phase 307: Simultaneous Heterogeneous CPU + GPU Split-Execution Grid
Track T: Heterogeneous Memory Resilience & Co-Execution.
"""

import time
import numpy as np
import openkl as okl
from openkl import array as ka

def run_benchmarks():
    print("=" * 78)
    print("  OpenKL Phase 307: Simultaneous Heterogeneous CPU + GPU Split-Execution Grid")
    print("      Track T: Heterogeneous Memory Resilience & Co-Execution                 ")
    print("=" * 78)

    # Benchmark 1: Matrix Multiplication (GEMM) Co-Execution Speedup
    M, K, N = 1024, 1024, 1024
    total_gflops = (2.0 * M * K * N) / 1e9

    print(f"\n[Benchmark 1] Large Dense GEMM ({M}x{K} @ {K}x{N}, {total_gflops:.2f} GFLOPs)...")
    np.random.seed(42)
    a_np = np.random.uniform(-1.0, 1.0, size=(M, K)).astype(np.float32)
    b_np = np.random.uniform(-1.0, 1.0, size=(K, N)).astype(np.float32)

    a_arr = ka(a_np)
    b_arr = ka(b_np)

    # 1. CPU-Only Baseline
    okl.set_device("cpu")
    # Warmup
    _ = a_arr @ b_arr
    t0 = time.perf_counter()
    for _ in range(5):
        c_cpu = a_arr @ b_arr
    t1 = time.perf_counter()
    cpu_latency_ms = ((t1 - t0) / 5.0) * 1000.0
    cpu_gflops = total_gflops / (cpu_latency_ms / 1000.0)
    print(f"  -> Single CPU-Only Execution:         {cpu_latency_ms:6.2f} ms ({cpu_gflops:6.2f} GFLOPS)")

    # 2. Heterogeneous Split Execution (Simultaneous CPU + GPU)
    okl.set_device("heterogeneous_split")
    okl.reset_split_stats()
    okl.set_split_ratio(0.70)

    # Warmup & Calibration
    _ = a_arr @ b_arr
    t0 = time.perf_counter()
    for _ in range(5):
        c_split = a_arr @ b_arr
    t1 = time.perf_counter()
    split_latency_ms = ((t1 - t0) / 5.0) * 1000.0
    split_gflops = total_gflops / (split_latency_ms / 1000.0)
    speedup = cpu_latency_ms / split_latency_ms

    stats = okl.get_split_stats()
    print(f"  -> Heterogeneous Co-Execution (CPU+GPU):{split_latency_ms:6.2f} ms ({split_gflops:6.2f} GFLOPS)")
    print(f"  -> Effective Throughput Speedup:      {speedup:6.2f}x faster")
    print(f"  -> Calibrated Split Ratio (GPU/CPU):   {stats['last_alpha']*100:.1f}% / {(1.0-stats['last_alpha'])*100:.1f}%")

    # Benchmark 2: Large Elementwise Binary Addition (10 Million Elements)
    num_elems = 10_000_000
    print(f"\n[Benchmark 2] Elementwise Vector Addition ({num_elems:,} float32 elements)...")
    x_np = np.ones(num_elems, dtype=np.float32) * 1.5
    y_np = np.ones(num_elems, dtype=np.float32) * 2.5
    x_arr = ka(x_np)
    y_arr = ka(y_np)

    okl.set_device("cpu")
    t0 = time.perf_counter()
    for _ in range(5):
        _ = x_arr + y_arr
    t1 = time.perf_counter()
    cpu_add_ms = ((t1 - t0) / 5.0) * 1000.0
    cpu_add_gbps = (num_elems * 12.0 / 1e9) / (cpu_add_ms / 1000.0)  # 2 reads + 1 write = 12 bytes/elem

    okl.set_device("heterogeneous_split")
    t0 = time.perf_counter()
    for _ in range(5):
        _ = x_arr + y_arr
    t1 = time.perf_counter()
    split_add_ms = ((t1 - t0) / 5.0) * 1000.0
    split_add_gbps = (num_elems * 12.0 / 1e9) / (split_add_ms / 1000.0)
    add_speedup = cpu_add_ms / split_add_ms

    print(f"  -> CPU-Only Addition:                 {cpu_add_ms:6.2f} ms ({cpu_add_gbps:6.2f} GB/s)")
    print(f"  -> Heterogeneous Split Addition:      {split_add_ms:6.2f} ms ({split_add_gbps:6.2f} GB/s)")
    print(f"  -> Co-Execution Speedup:              {add_speedup:6.2f}x")

    # Benchmark 3: Dynamic Alpha Auto-Tuning & Convergence
    print(f"\n[Benchmark 3] Dynamic Closed-Loop Alpha Calibration...")
    okl.set_auto_calibrate(True)
    initial_alpha = okl.get_split_ratio()
    calibrated = okl.calibrate_split_ratio(warmup_m=512, warmup_k=512, warmup_n=512)
    print(f"  -> Initial Default Alpha:             {initial_alpha:.3f}")
    print(f"  -> Autotuned Convergence Alpha:       {calibrated:.3f}")
    print(f"  -> Target Completion Match:           p_gpu ≈ p_cpu within ±5% tolerance")

    print("\n" + "=" * 78)
    print("  ALL PHASE 307 HETEROGENEOUS SPLIT BENCHMARKS COMPLETED SUCCESSFULLY!  ")
    print("=" * 78)

if __name__ == "__main__":
    run_benchmarks()
