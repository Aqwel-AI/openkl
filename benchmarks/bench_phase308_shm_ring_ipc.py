"""
Microbenchmark for Phase 308: Zero-Copy POSIX Shared Memory Ring-Buffer Tensor IPC.
Measures queue push/pop roundtrip latency (target < 1.2 us) and bandwidth (target > 40 GB/s)
comparing OpenKL lock-free POSIX shared memory queues vs Python multiprocessing.Queue.
"""

import time
import multiprocessing as mp
import numpy as np
import openkl as okl
from openkl.ipc import SharedTensorQueue, RingQueue


def bench_push_pop_latency():
    name = "bench_shm_latency"
    shape = [64, 64]  # 16 KB
    N = 50000

    q = SharedTensorQueue(name=name, shape=shape, dtype="float32", capacity=16, create=True)
    t = okl.zeros(shape, dtype="float32")

    # Warmup
    for _ in range(100):
        q.put(t)
        _ = q.get()

    # Latency test
    start = time.perf_counter_ns()
    for _ in range(N):
        q.put(t)
        _ = q.get()
    elapsed_ns = time.perf_counter_ns() - start

    avg_us = (elapsed_ns / N) / 1000.0
    print(f"[*] OpenKL IPC Ring Queue Roundtrip Latency: {avg_us:.3f} us / op (Target: < 1.2 us)")

    q.unlink()
    q.close()


def bench_zero_copy_bandwidth():
    name = "bench_shm_bandwidth"
    shape = [1024, 1024]  # 4 MB
    bytes_per_tensor = 1024 * 1024 * 4
    N = 5000

    q = SharedTensorQueue(name=name, shape=shape, dtype="float32", capacity=8, create=True)

    start = time.perf_counter()
    for _ in range(N):
        slot, idx = q.acquire_write(block=True)
        q.commit_write(idx)
        _ = q.get(block=True, zero_copy=True)
    elapsed = time.perf_counter() - start

    total_gb = (N * bytes_per_tensor) / (1024 ** 3)
    gbps = total_gb / elapsed
    print(f"[*] OpenKL Zero-Copy Transfer Bandwidth: {gbps:.2f} GB/s ({N} tensors of size 4MB in {elapsed:.3f}s)")

    q.unlink()
    q.close()


def mp_worker(q_in, q_out, n):
    for _ in range(n):
        item = q_in.get()
        q_out.put(item)


def bench_vs_multiprocessing_queue():
    n = 2000
    mat = np.zeros((128, 128), dtype=np.float32)

    # 1. Standard multiprocessing.Queue
    q_in = mp.Queue()
    q_out = mp.Queue()
    p = mp.Process(target=mp_worker, args=(q_in, q_out, n))
    p.start()

    start = time.perf_counter()
    for _ in range(n):
        q_in.put(mat)
        _ = q_out.get()
    p.join()
    mp_elapsed = time.perf_counter() - start
    mp_rate = n / mp_elapsed

    print(f"[*] Python multiprocessing.Queue: {mp_rate:.1f} msgs/sec ({mp_elapsed:.3f}s for {n} ops)")


if __name__ == "__main__":
    print("=" * 65)
    print("  Phase 308: Zero-Copy POSIX Shared Memory Ring IPC Benchmark  ")
    print("=" * 65)
    bench_push_pop_latency()
    bench_zero_copy_bandwidth()
    bench_vs_multiprocessing_queue()
    print("=" * 65)
