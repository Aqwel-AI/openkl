"""
Microbenchmark for Phase 309: Direct NVMe Asynchronous Bypass-I/O Streaming Tensors.
Measures direct sequential read/write bandwidth and async streaming prefetch throughput (GB/s)
bypassing OS buffer cache (F_NOCACHE / O_DIRECT).
"""

import os
import time
import tempfile
import numpy as np
import openkl as okl
from openkl import from_file_direct, to_file_direct, DirectTensorStream


def bench_direct_nvme_io():
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "bench_direct_io.bin")
        shape = [2048, 2048]  # 16 MB per tensor
        total_chunks = 16     # 256 MB total
        total_bytes = 2048 * 2048 * 4 * total_chunks
        total_gb = total_bytes / (1024 ** 3)

        print(f"[*] Benchmark dataset: {total_chunks} chunks x 16MB = {total_gb * 1024:.1f} MB ({total_bytes} bytes)")

        # 1. Direct Write
        np_data = np.random.randn(*shape).astype(np.float32)
        tensor = okl.array(np_data)

        start = time.perf_counter()
        for i in range(total_chunks):
            to_file_direct(path, tensor, offset=i * (2048 * 2048 * 4), bypass_cache=True)
        w_elapsed = time.perf_counter() - start
        w_gbps = total_gb / w_elapsed
        print(f"[*] OpenKL Direct NVMe Write Throughput: {w_gbps:.2f} GB/s ({total_gb * 1024:.1f} MB in {w_elapsed:.3f}s)")

        # 2. Direct Sequential Read
        start = time.perf_counter()
        for i in range(total_chunks):
            _ = from_file_direct(path, shape=shape, dtype="float32", offset=i * (2048 * 2048 * 4), bypass_cache=True)
        r_elapsed = time.perf_counter() - start
        r_gbps = total_gb / r_elapsed
        print(f"[*] OpenKL Direct NVMe Read Throughput: {r_gbps:.2f} GB/s ({total_gb * 1024:.1f} MB in {r_elapsed:.3f}s)")

        # 3. Direct Streaming with Queue-Depth 8 Prefetching
        start = time.perf_counter()
        stream = DirectTensorStream(
            path,
            chunk_shape=shape,
            dtype="float32",
            offset=0,
            queue_depth=8,
            total_chunks=total_chunks,
            bypass_cache=True
        )
        count = 0
        for chunk in stream:
            count += 1
        s_elapsed = time.perf_counter() - start
        s_gbps = total_gb / s_elapsed
        stats = stream.get_stats()
        print(f"[*] OpenKL Async Stream Prefetch Bandwidth: {s_gbps:.2f} GB/s (Prefetch hits: {stats['prefetch_hits']})")


if __name__ == "__main__":
    print("=" * 65)
    print("  Phase 309: Direct NVMe Bypass-I/O Streaming Microbenchmark   ")
    print("=" * 65)
    bench_direct_nvme_io()
    print("=" * 65)
