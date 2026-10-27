"""Phase 318 Microbenchmark: Deterministic Time-Travel & Nanosecond CoW Checkpointing.
Verifies < 2.5 us snapshot creation latency on multi-megabyte tensor parameters.
"""

import time
import numpy as np
import openkl as okl
from openkl.snapshot import CoWCheckpoint


def run_benchmark():
    # 10 Million Float32 Parameters = 40 MB
    num_params = 10_000_000
    params = np.ones(num_params, dtype=np.float32)

    chk = CoWCheckpoint({"model_weights": params})

    # Warmup
    for _ in range(20):
        _ = chk.create_checkpoint()

    # Benchmark snapshot creation latency
    iterations = 50000
    t0 = time.perf_counter()
    for i in range(iterations):
        _ = chk.create_checkpoint(f"snap_{i}")
    t1 = time.perf_counter()

    elapsed_sec = t1 - t0
    latency_us = (elapsed_sec / iterations) * 1e6
    snapshots_per_sec = iterations / elapsed_sec

    print("\n" + "=" * 60)
    print("  PHASE 318 BENCHMARK: Nanosecond CoW Checkpointing")
    print("=" * 60)
    print(f"Tensor Size:               {num_params * 4 / (1024 * 1024):.1f} MB (10,000,000 parameters)")
    print(f"Total Snapshots Taken:     {iterations:,}")
    print(f"Total Elapsed Time:        {elapsed_sec * 1000.0:.2f} ms")
    print(f"Snapshot Creation Latency: {latency_us:.3f} us (Target < 2.50 us)")
    print(f"Snapshots / Second:        {snapshots_per_sec:,.0f} snaps/sec")
    print("=" * 60)

    # Rollback verification
    snap = chk.create_checkpoint("eval")
    params += 55.5
    assert not np.isclose(params[0], 1.0)
    chk.restore(snap)
    assert np.isclose(params[0], 1.0)

    assert latency_us <= 2.50, f"Snapshot creation latency {latency_us:.3f} us exceeds 2.50 us target"
    print("[PASS] Phase 318 Microbenchmark Successfully Verified!")


if __name__ == "__main__":
    run_benchmark()
