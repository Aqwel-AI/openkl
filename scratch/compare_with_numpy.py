import math
import time
import numpy as np
import openkl as okl
import openkl.numpy as knp
from openkl.jit import jit as okl_jit, relu as okl_relu


def benchmark_gemm():
    results = []
    print("\n================================================================================")
    print("1. MATRIX MULTIPLICATION (GEMM): a @ b")
    print("================================================================================")
    for N, iters in [(128, 500), (512, 100), (1024, 20), (2048, 5)]:
        # NumPy setup
        a_np = (np.random.randn(N, N) * 0.1).astype(np.float32)
        b_np = (np.random.randn(N, N) * 0.1).astype(np.float32)
        
        # OpenKL setup
        a_knp = knp.array(a_np)
        b_knp = knp.array(b_np)
        
        # Warmup
        _ = a_np @ b_np
        _ = a_knp @ b_knp
        
        # Benchmark NumPy (OpenBLAS / Accelerate)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = a_np @ b_np
        t_np = (time.perf_counter() - t0) / iters
        
        # Benchmark OpenKL (Hardware AMX / Apple Accelerate tiled)
        t0 = time.perf_counter()
        for _ in range(iters):
            _ = a_knp @ b_knp
        t_knp = (time.perf_counter() - t0) / iters
        
        speedup = t_np / t_knp
        gflops = (2.0 * N * N * N) / (t_knp * 1e9)
        winner = "OpenKL (WIN)" if speedup >= 1.05 else ("NumPy (WIN)" if speedup <= 0.95 else "TIE")
        
        print(f"  Matrix {N}x{N} ({iters} runs):")
        print(f"    NumPy:   {t_np * 1000:.3f} ms")
        print(f"    OpenKL:  {t_knp * 1000:.3f} ms  ({gflops:.1f} GFLOPS) -> Speedup: {speedup:.2f}x [{winner}]")
        results.append(("GEMM", f"{N}x{N}", t_np, t_knp, speedup, winner))
    return results


def benchmark_elementwise():
    results = []
    print("\n================================================================================")
    print("2. ELEMENTWISE ARITHMETIC & TRANSCENDENTAL FUNCTIONS")
    print("================================================================================")
    # Test 1: Vector Add (N = 10,000,000)
    N = 10_000_000
    iters = 20
    x_np = (np.random.randn(N) * 0.1).astype(np.float32)
    y_np = (np.random.randn(N) * 0.1).astype(np.float32)
    x_knp = knp.array(x_np)
    y_knp = knp.array(y_np)

    # Warmup
    _ = x_np + y_np
    _ = x_knp + y_knp

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = x_np + y_np
    t_np = (time.perf_counter() - t0) / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = x_knp + y_knp
    t_knp = (time.perf_counter() - t0) / iters

    speedup = t_np / t_knp
    bandwidth = (3 * N * 4) / (t_knp * 1e9)
    winner = "OpenKL (WIN)" if speedup >= 1.05 else ("NumPy (WIN)" if speedup <= 0.95 else "TIE")
    print(f"  Vector Add 10M elements ({iters} runs):")
    print(f"    NumPy:   {t_np * 1000:.3f} ms")
    print(f"    OpenKL:  {t_knp * 1000:.3f} ms  ({bandwidth:.1f} GB/s) -> Speedup: {speedup:.2f}x [{winner}]")
    results.append(("Elementwise", "Vector Add 10M", t_np, t_knp, speedup, winner))

    # Test 2: Exp (Transcendental, N = 2,000,000)
    N_tr = 2_000_000
    iters_tr = 20
    a_np = (np.random.randn(N_tr) * 0.1).astype(np.float32)
    a_knp = knp.array(a_np)

    _ = np.exp(a_np)
    _ = knp.exp(a_knp)

    t0 = time.perf_counter()
    for _ in range(iters_tr):
        _ = np.exp(a_np)
    t_np = (time.perf_counter() - t0) / iters_tr

    t0 = time.perf_counter()
    for _ in range(iters_tr):
        _ = knp.exp(a_knp)
    t_knp = (time.perf_counter() - t0) / iters_tr

    speedup = t_np / t_knp
    winner = "OpenKL (WIN)" if speedup >= 1.05 else ("NumPy (WIN)" if speedup <= 0.95 else "TIE")
    print(f"  Vector Exp 2M elements ({iters_tr} runs):")
    print(f"    NumPy:   {t_np * 1000:.3f} ms")
    print(f"    OpenKL:  {t_knp * 1000:.3f} ms -> Speedup: {speedup:.2f}x [{winner}]")
    results.append(("Elementwise", "Vector Exp 2M", t_np, t_knp, speedup, winner))

    return results


def benchmark_reductions():
    results = []
    print("\n================================================================================")
    print("3. REDUCTIONS (SUM, MEAN, MAX): N = 10,000,000")
    print("================================================================================")
    N = 10_000_000
    iters = 30
    x_np = (np.random.randn(N) * 0.1).astype(np.float32)
    x_knp = knp.array(x_np)

    # 1. Sum
    _ = np.sum(x_np)
    _ = knp.sum(x_knp)

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = np.sum(x_np)
    t_np_sum = (time.perf_counter() - t0) / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = knp.sum(x_knp)
    t_knp_sum = (time.perf_counter() - t0) / iters

    speedup_sum = t_np_sum / t_knp_sum
    winner_sum = "OpenKL (WIN)" if speedup_sum >= 1.05 else ("NumPy (WIN)" if speedup_sum <= 0.95 else "TIE")
    print(f"  Vector Sum 10M:")
    print(f"    NumPy:   {t_np_sum * 1000:.3f} ms")
    print(f"    OpenKL:  {t_knp_sum * 1000:.3f} ms -> Speedup: {speedup_sum:.2f}x [{winner_sum}]")
    results.append(("Reduction", "Sum 10M", t_np_sum, t_knp_sum, speedup_sum, winner_sum))

    # 2. Mean
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = np.mean(x_np)
    t_np_mean = (time.perf_counter() - t0) / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = knp.mean(x_knp)
    t_knp_mean = (time.perf_counter() - t0) / iters

    speedup_mean = t_np_mean / t_knp_mean
    winner_mean = "OpenKL (WIN)" if speedup_mean >= 1.05 else ("NumPy (WIN)" if speedup_mean <= 0.95 else "TIE")
    print(f"  Vector Mean 10M:")
    print(f"    NumPy:   {t_np_mean * 1000:.3f} ms")
    print(f"    OpenKL:  {t_knp_mean * 1000:.3f} ms -> Speedup: {speedup_mean:.2f}x [{winner_mean}]")
    results.append(("Reduction", "Mean 10M", t_np_mean, t_knp_mean, speedup_mean, winner_mean))

    return results


def benchmark_fused_jit_pipeline():
    results = []
    print("\n================================================================================")
    print("4. FUSED JIT KERNEL COMPILATION vs CHAINED NUMPY OPS")
    print("   Operation: Y = relu(A * B + C) on 2,000,000 elements")
    print("================================================================================")
    N = 2_000_000
    iters = 50
    a_np = (np.random.randn(N) * 0.1).astype(np.float32)
    b_np = (np.random.randn(N) * 0.1).astype(np.float32)
    c_np = (np.random.randn(N) * 0.1).astype(np.float32)

    # Chained NumPy: allocates 2 temporary arrays (A*B, then (A*B)+C, then np.maximum)
    def numpy_fused_workload(a, b, c):
        return np.maximum(a * b + c, 0.0)

    # OpenKL JIT compiled fused kernel: 1 pass in SRAM registers, 0 temporary DRAM buffers
    @okl_jit
    def openkl_fused_workload(a, b, c):
        return okl_relu(a * b + c)

    a_knp = knp.array(a_np)
    b_knp = knp.array(b_np)
    c_knp = knp.array(c_np)

    # Warmup
    _ = numpy_fused_workload(a_np, b_np, c_np)
    _ = openkl_fused_workload(a_knp, b_knp, c_knp)

    # Benchmark NumPy
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = numpy_fused_workload(a_np, b_np, c_np)
    t_np = (time.perf_counter() - t0) / iters

    # Benchmark OpenKL JIT Fused
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = openkl_fused_workload(a_knp, b_knp, c_knp)
    t_knp = (time.perf_counter() - t0) / iters

    speedup = t_np / t_knp
    winner = "OpenKL (WIN)" if speedup >= 1.05 else ("NumPy (WIN)" if speedup <= 0.95 else "TIE")
    print(f"  Multi-Op Expression relu(A * B + C):")
    print(f"    NumPy (3 separate DRAM passes): {t_np * 1000:.3f} ms")
    print(f"    OpenKL JIT (1 fused pass):      {t_knp * 1000:.3f} ms -> Speedup: {speedup:.2f}x [{winner}]")
    results.append(("Kernel Fusion", "relu(A*B + C)", t_np, t_knp, speedup, winner))
    return results


def benchmark_specialized_ai_ops():
    results = []
    print("\n================================================================================")
    print("5. MODERN AI WORKLOADS: FlashAttention vs Native NumPy")
    print("   Attention: Q, K, V [Batch=2, Heads=4, SeqLen=256, HeadDim=64]")
    print("================================================================================")
    B, H, S, D = 2, 4, 256, 64
    iters = 20

    Q_np = (np.random.randn(B, H, S, D) * 0.1).astype(np.float32)
    K_np = (np.random.randn(B, H, S, D) * 0.1).astype(np.float32)
    V_np = (np.random.randn(B, H, S, D) * 0.1).astype(np.float32)

    def numpy_attention(q, k, v):
        scale = 1.0 / math.sqrt(D)
        # Q @ K.T -> [B, H, S, S]
        scores = np.einsum("bhqd,bhkd->bhqk", q, k) * scale
        scores_max = np.max(scores, axis=-1, keepdims=True)
        exp_scores = np.exp(scores - scores_max)
        attn_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        return np.einsum("bhqk,bhkd->bhqd", attn_weights, v)

    # Warmup
    _ = numpy_attention(Q_np, K_np, V_np)

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = numpy_attention(Q_np, K_np, V_np)
    t_np = (time.perf_counter() - t0) / iters

    # OpenKL FlashAttention
    q_arr = knp.array(Q_np)
    k_arr = knp.array(K_np)
    v_arr = knp.array(V_np)

    cfg = okl._openkl.FlashAttentionConfig()
    cfg.scale = 1.0 / math.sqrt(D)
    cfg.is_causal = False
    cfg.block_r = 16
    cfg.block_c = 16

    _ = okl._openkl.flash_attention_forward(q_arr._handle, k_arr._handle, v_arr._handle, cfg)

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = okl._openkl.flash_attention_forward(q_arr._handle, k_arr._handle, v_arr._handle, cfg)
    t_knp = (time.perf_counter() - t0) / iters

    speedup = t_np / t_knp
    winner = "OpenKL (WIN)" if speedup >= 1.05 else ("NumPy (WIN)" if speedup <= 0.95 else "TIE")
    print(f"  FlashAttention-2 Forward:")
    print(f"    NumPy (Unfused O(N^2) DRAM): {t_np * 1000:.3f} ms")
    print(f"    OpenKL FlashAttention:       {t_knp * 1000:.3f} ms -> Speedup: {speedup:.2f}x [{winner}]")
    results.append(("Specialized AI", "FlashAttention (SeqLen=256)", t_np, t_knp, speedup, winner))

    return results


def benchmark_small_array_overhead():
    results = []
    print("\n================================================================================")
    print("6. SMALL ARRAY MICRO-DISPATCH & SCALAR INDEXING (NumPy Advantage Case)")
    print("================================================================================")
    # Benchmark small array operations where Python wrapper overhead dominates
    N = 16
    iters = 20_000
    a_np = np.ones(N, dtype=np.float32)
    b_np = np.ones(N, dtype=np.float32)

    a_knp = knp.array(a_np)
    b_knp = knp.array(b_np)

    # 1. Micro-dispatch: a + b on length 16
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = a_np + b_np
    t_np_micro = (time.perf_counter() - t0) / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = a_knp + b_knp
    t_knp_micro = (time.perf_counter() - t0) / iters

    speedup_micro = t_np_micro / t_knp_micro
    winner_micro = "OpenKL (WIN)" if speedup_micro >= 1.05 else ("NumPy (WIN)" if speedup_micro <= 0.95 else "TIE")
    print(f"  Micro-Array Add (N = 16):")
    print(f"    NumPy:   {t_np_micro * 1e6:.2f} µs")
    print(f"    OpenKL:  {t_knp_micro * 1e6:.2f} µs -> Speedup: {speedup_micro:.2f}x [{winner_micro}]")
    results.append(("Micro-Dispatch", "Array Add (N=16)", t_np_micro, t_knp_micro, speedup_micro, winner_micro))

    # 2. Scalar indexing: a[0]
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = a_np[0]
    t_np_idx = (time.perf_counter() - t0) / iters

    t0 = time.perf_counter()
    for _ in range(iters):
        _ = a_knp[0]
    t_knp_idx = (time.perf_counter() - t0) / iters

    speedup_idx = t_np_idx / t_knp_idx
    winner_idx = "OpenKL (WIN)" if speedup_idx >= 1.05 else ("NumPy (WIN)" if speedup_idx <= 0.95 else "TIE")
    print(f"  Scalar Indexing a[0]:")
    print(f"    NumPy:   {t_np_idx * 1e6:.2f} µs")
    print(f"    OpenKL:  {t_knp_idx * 1e6:.2f} µs -> Speedup: {speedup_idx:.2f}x [{winner_idx}]")
    results.append(("Micro-Dispatch", "Scalar a[0]", t_np_idx, t_knp_idx, speedup_idx, winner_idx))

    return results


def main():
    print("================================================================================")
    print("          OPENKL vs NUMPY REAL-WORLD HEAD-TO-HEAD BENCHMARK SUITE               ")
    print("================================================================================")
    all_results = []
    all_results.extend(benchmark_gemm())
    all_results.extend(benchmark_elementwise())
    all_results.extend(benchmark_reductions())
    all_results.extend(benchmark_fused_jit_pipeline())
    all_results.extend(benchmark_specialized_ai_ops())
    all_results.extend(benchmark_small_array_overhead())

    print("\n================================================================================")
    print("                     EXECUTIVE SCORECARD & SUMMARY                              ")
    print("================================================================================")
    print(f"{'Category':<16} | {'Benchmark Test':<28} | {'NumPy':<10} | {'OpenKL':<10} | {'Speedup':<8} | {'Outcome'}")
    print("-" * 88)
    for cat, test, t_np, t_knp, spd, win in all_results:
        np_str = f"{t_np*1000:.3f} ms" if t_np >= 1e-3 else f"{t_np*1e6:.1f} µs"
        knp_str = f"{t_knp*1000:.3f} ms" if t_knp >= 1e-3 else f"{t_knp*1e6:.1f} µs"
        print(f"{cat:<16} | {test:<28} | {np_str:<10} | {knp_str:<10} | {spd:.2f}x   | {win}")
    print("================================================================================\n")


if __name__ == "__main__":
    main()
