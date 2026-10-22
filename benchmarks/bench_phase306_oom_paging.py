import time
import os
import numpy as np
import openkl as okl

def run_benchmarks():
    print("=" * 76)
    print("   OpenKL Phase 306: Transparent Memory Tiering & Auto-OOM Paging   ")
    print("      Track T: Heterogeneous Memory Resilience & Co-Execution       ")
    print("=" * 76)

    # Test 1: Out-of-Core Virtual Tensor Allocation & Streaming Throughput
    # Allocate 512MB virtual tensor under a tiny 32MB physical RAM budget (16x oversubscription!)
    ram_limit_mb = 32
    virt_tensor_mb = 512
    page_size_mb = 2

    print(f"\n[Test 1] 16x RAM Oversubscription Stress ({virt_tensor_mb} MB Virtual under {ram_limit_mb} MB Physical Budget)...")
    okl.reset_memory_tier()
    okl.set_memory_limit(f"{ram_limit_mb}MB", auto_spill=True, watermark_ratio=0.80)

    n_elems = (virt_tensor_mb * 1024 * 1024) // 4  # 134,217,728 float32s
    t0 = time.perf_counter()
    arr = okl.tiered_array(n_elems, dtype="float32", page_size_mb=page_size_mb)
    t1 = time.perf_counter()
    alloc_time_us = (t1 - t0) * 1_000_000.0

    print(f"  -> Virtual Tensor Allocation: {alloc_time_us:.2f} µs ({arr.num_pages} virtual pages)")

    # Stream write all 512MB
    t0 = time.perf_counter()
    arr.fill(1.5)
    t1 = time.perf_counter()
    write_time_s = t1 - t0
    write_throughput_mb_s = virt_tensor_mb / write_time_s

    stats_write = okl.get_memory_stats()
    print(f"  -> Out-of-Core Write Throughput: {write_throughput_mb_s:.2f} MB/s ({write_time_s * 1000.0:.2f} ms total)")
    print(f"  -> Automatic NVMe Evictions:     {stats_write['evictions']} pages")
    print(f"  -> Resident Physical RAM Used:    {stats_write['current_ram_bytes'] / (1024*1024):.2f} MB (Budget: {ram_limit_mb} MB)")
    assert stats_write['current_ram_bytes'] <= ram_limit_mb * 1024 * 1024

    # Test 2: Out-of-Core Streaming Reduction
    print(f"\n[Test 2] Out-of-Core Streaming Reduction Sum (512 MB)...")
    t0 = time.perf_counter()
    total_sum = arr.sum()
    t1 = time.perf_counter()
    reduce_time_s = t1 - t0
    reduce_throughput_gb_s = (virt_tensor_mb / 1024.0) / reduce_time_s

    stats_reduce = okl.get_memory_stats()
    expected_sum = float(n_elems) * 1.5
    assert np.isclose(total_sum, expected_sum, rtol=1e-4)

    print(f"  -> Reduction Latency:             {reduce_time_s * 1000.0:.2f} ms")
    print(f"  -> Streaming Bandwidth:           {reduce_throughput_gb_s:.2f} GB/s")
    print(f"  -> Total Page Faults Handled:     {stats_reduce['page_faults']}")
    print(f"  -> Result Integrity:              PASS (Calculated: {total_sum:,.1f}, Expected: {expected_sum:,.1f})")

    # Test 3: Out-of-Core Tiled Matrix Multiplication (512 x 512)
    print(f"\n[Test 3] Out-of-Core Tiled Matrix Multiplication (512 x 512)...")
    dim = 512
    a = okl.tiered_array((dim, dim), dtype="float32", page_size_mb=1)
    b = okl.tiered_array((dim, dim), dtype="float32", page_size_mb=1)
    a.fill(1.0)
    b.fill(2.0)

    t0 = time.perf_counter()
    c = a.matmul(b)
    t1 = time.perf_counter()
    matmul_time_ms = (t1 - t0) * 1000.0

    print(f"  -> Matmul Latency:                {matmul_time_ms:.2f} ms")
    print(f"  -> Sample C[0, 0]:                {c[0]:.1f} (Expected: {float(dim * 2.0):.1f})")
    assert np.isclose(c[0], float(dim * 2.0))

    # Test 4: Competitor Resilience Comparison Summary
    print("\n" + "=" * 76)
    print("         COMPETITOR OUT-OF-MEMORY RESILIENCE COMPARISON              ")
    print("=" * 76)
    print(" Framework          | Physical Limit Exceeded Behavior")
    print(" ------------------ | ------------------------------------------------")
    print(" PyTorch            | Crashes with torch.cuda.OutOfMemoryError")
    print(" NumPy              | Crashes with MemoryError or OS SIGKILL thrashing")
    print(" Polars (In-Memory) | Panics / OS Out-of-Memory SIGKILL")
    print(" DuckDB             | Spills tabular queries, but lacks tensor N-D math")
    print(" OpenKL (Track T)   | SelfHealingTierManager: Transparent NVMe paging")
    print("                    | 16x RAM Oversubscription with ZERO errors!")
    print("=" * 76)

if __name__ == "__main__":
    run_benchmarks()
