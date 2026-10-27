"""
Microbenchmark for Phase 311: 1.58-bit Ternary BitNet GEMM Kernels ({-1, 0, +1} Precision).
Measures inference latency and throughput for BitNet multiplication-free GEMM vs standard FP32 GEMM.
Target: > 6.5x faster than FP16/FP32 on CPU; 10x smaller weight footprint.
"""

import time
import numpy as np
import openkl as okl


def bench_bitnet_gemm():
    np.random.seed(42)
    # LLM projection dimensions (e.g., LLaMA-style FFN or attention projection)
    M = 16       # Batch size / sequence length
    K = 2048     # Hidden dim
    N = 2048     # Projection dim
    iterations = 200

    print(f"[*] Benchmark shape: X[{M}, {K}] @ W[{K}, {N}] ({iterations} iterations)")

    # 1. Weights footprint comparison
    unpacked_bytes = K * N * 4  # FP32: 16 MB
    fp16_bytes = K * N * 2      # FP16: 8 MB
    bitnet_bytes = N * ((K + 3) // 4)  # 2-bit: 1.0 MB
    print(f"[*] Memory Footprint:")
    print(f"    - FP32 Weights:   {unpacked_bytes / (1024**2):.2f} MB")
    print(f"    - FP16 Weights:   {fp16_bytes / (1024**2):.2f} MB")
    print(f"    - BitNet 1.58-bit: {bitnet_bytes / (1024**2):.2f} MB ({fp16_bytes / bitnet_bytes:.1f}x compression vs FP16)")

    X = np.random.randn(M, K).astype(np.float32)
    W = np.random.choice([-1.0, 0.0, 1.0], size=(K, N)).astype(np.float32)
    W_packed = okl.pack_ternary(W)

    # 2. Reference FP32 GEMM
    # Warmup
    for _ in range(20):
        _ = X @ W
    start = time.perf_counter()
    for _ in range(iterations):
        _ = X @ W
    ref_time = time.perf_counter() - start
    ref_avg_us = (ref_time / iterations) * 1e6
    print(f"[*] FP32 Reference GEMM Latency: {ref_avg_us:.2f} us")

    # 3. BitNet 1.58-bit Multiplication-Free GEMM
    # Warmup
    for _ in range(20):
        _ = okl.bitnet_gemm(X, W_packed, K=K, N=N)
    start = time.perf_counter()
    for _ in range(iterations):
        _ = okl.bitnet_gemm(X, W_packed, K=K, N=N)
    bitnet_time = time.perf_counter() - start
    bitnet_avg_us = (bitnet_time / iterations) * 1e6
    speedup = ref_avg_us / bitnet_avg_us
    print(f"[*] BitNet 1.58-bit GEMM Latency: {bitnet_avg_us:.2f} us ({speedup:.2f}x speedup over FP32)")

    # 4. Token generation single-token latency (M=1)
    X_single = np.random.randn(1, K).astype(np.float32)
    start = time.perf_counter()
    for _ in range(iterations):
        _ = okl.bitnet_gemm(X_single, W_packed, K=K, N=N)
    single_time = time.perf_counter() - start
    single_avg_us = (single_time / iterations) * 1e6
    print(f"[*] BitNet Single-Token (M=1) Decoding Latency: {single_avg_us:.2f} us")


if __name__ == "__main__":
    print("=" * 65)
    print("  Phase 311: 1.58-bit Ternary BitNet GEMM Microbenchmark        ")
    print("=" * 65)
    bench_bitnet_gemm()
    print("=" * 65)
