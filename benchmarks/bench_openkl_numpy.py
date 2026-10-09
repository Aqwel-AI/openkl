"""
OpenKL vs NumPy: Comprehensive Performance & Latency Benchmark Suite.
Measures real-world hardware throughput, allocation latency, UFuncs, and LAPACK GEMM solvers.
"""

import time
import numpy as np
import openkl as okl
import openkl.numpy as knp
np.seterr(all="ignore")

def time_fn(fn, warmups=3, iters=10):
    for _ in range(warmups):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    t1 = time.perf_counter()
    return ((t1 - t0) / iters) * 1000.0  # ms

def main():
    print("=" * 80)
    print("      OpenKL vs. NumPy: Hardware-Accelerated Benchmark Suite")
    print(f"      Platform: Apple Silicon (macOS) | OpenKL: {okl.__version__ if hasattr(okl, '__version__') else '0.1.0'}")
    print("=" * 80)

    results = []

    # --------------------------------------------------------------------------
    # 1. Allocation & Memory Slicing (Module 1)
    # --------------------------------------------------------------------------
    N_10M = 10_000_000

    t_alloc_np = time_fn(lambda: np.zeros(N_10M, dtype=np.float64), iters=20)
    t_alloc_kl = time_fn(lambda: knp.zeros(N_10M, dtype="float64"), iters=20)
    results.append(("10M Float64 Buffer Allocation", t_alloc_np, t_alloc_kl))

    # Slicing latency: 10,000 slices
    arr_np = np.zeros((1000, 1000), dtype=np.float64)
    arr_kl = knp.zeros((1000, 1000), dtype="float64")
    def slice_np():
        for i in range(100):
            _ = arr_np[i:i+50, i:i+50]
    def slice_kl():
        for i in range(100):
            _ = arr_kl[i:i+50, i:i+50]
    t_slice_np = time_fn(slice_np, iters=20) / 100 * 1e6  # ns per slice
    t_slice_kl = time_fn(slice_kl, iters=20) / 100 * 1e6  # ns per slice
    results.append(("Strided View Slicing Latency (ns)", t_slice_np, t_slice_kl))

    # --------------------------------------------------------------------------
    # 2. UFuncs & Vectorized Arithmetic (Module 2)
    # --------------------------------------------------------------------------
    x_np = np.ones(N_10M, dtype=np.float64) * 1.5
    y_np = np.ones(N_10M, dtype=np.float64) * 2.5
    x_kl = knp.array(x_np)
    y_kl = knp.array(y_np)

    # Vector Addition
    t_add_np = time_fn(lambda: x_np + y_np, iters=10)
    t_add_kl = time_fn(lambda: x_kl + y_kl, iters=10)
    results.append(("10M Element Addition (+)", t_add_np, t_add_kl))

    # Vector Multiplication
    t_mul_np = time_fn(lambda: x_np * y_np, iters=10)
    t_mul_kl = time_fn(lambda: x_kl * y_kl, iters=10)
    results.append(("10M Element Multiplication (*)", t_mul_np, t_mul_kl))

    # In-place Addition (+=)
    x_np_copy = x_np.copy()
    x_kl_copy = knp.array(x_np_copy)
    t_iadd_np = time_fn(lambda: x_np_copy.__iadd__(y_np), iters=10)
    t_iadd_kl = time_fn(lambda: x_kl_copy.__iadd__(y_kl), iters=10)
    results.append(("10M Element In-Place Add (+=)", t_iadd_np, t_iadd_kl))

    # Transcendentals: exp(x)
    x_small_np = np.random.uniform(0.1, 1.0, 5_000_000).astype(np.float64)
    x_small_kl = knp.array(x_small_np)
    t_exp_np = time_fn(lambda: np.exp(x_small_np), iters=10)
    t_exp_kl = time_fn(lambda: knp.exp(x_small_kl), iters=10)
    results.append(("5M Elements Exponential exp(x)", t_exp_np, t_exp_kl))

    # Trigonometric: sin(x)
    t_sin_np = time_fn(lambda: np.sin(x_small_np), iters=10)
    t_sin_kl = time_fn(lambda: knp.sin(x_small_kl), iters=10)
    results.append(("5M Elements Trigonometric sin(x)", t_sin_np, t_sin_kl))

    # Reduction: sum()
    t_sum_np = time_fn(lambda: np.sum(x_np), iters=15)
    t_sum_kl = time_fn(lambda: knp.sum(x_kl), iters=15)
    results.append(("10M Elements Reduction sum()", t_sum_np, t_sum_kl))

    # 2D Outer Broadcasting: (4000, 1) + (1, 4000) -> (4000, 4000)
    grid_col_np = np.ones((4000, 1), dtype=np.float64)
    grid_row_np = np.ones((1, 4000), dtype=np.float64)
    grid_col_kl = knp.array(grid_col_np)
    grid_row_kl = knp.array(grid_row_np)
    t_bc_np = time_fn(lambda: grid_col_np + grid_row_np, iters=5)
    t_bc_kl = time_fn(lambda: grid_col_kl + grid_row_kl, iters=5)
    results.append(("4000x4000 Outer Grid Broadcast Add", t_bc_np, t_bc_kl))

    # Function Vectorization (Phase 117): lambda x, y: x**2 + 2*y + 1
    v_fn = lambda x, y: x**2 + 2*y + 1
    v_x_np = np.random.randn(50_000).astype(np.float64)
    v_y_np = np.random.randn(50_000).astype(np.float64)
    v_x_kl = knp.array(v_x_np)
    v_y_kl = knp.array(v_y_np)
    np_vec_fn = np.vectorize(v_fn)
    kl_vec_fn = knp.vectorize(v_fn)
    t_vec_np = time_fn(lambda: np_vec_fn(v_x_np, v_y_np), warmups=1, iters=3)
    t_vec_kl = time_fn(lambda: kl_vec_fn(v_x_kl, v_y_kl), warmups=1, iters=3)
    results.append(("50k UDF Vectorize (AST/SIMD)", t_vec_np, t_vec_kl))

    # --------------------------------------------------------------------------
    # 3. Linear Algebra & Matrix Acceleration (Module 3)
    # --------------------------------------------------------------------------
    # 1024x1024 Float32 GEMM
    A1024_np = np.random.randn(1024, 1024).astype(np.float32)
    B1024_np = np.random.randn(1024, 1024).astype(np.float32)
    A1024_kl = knp.array(A1024_np)
    B1024_kl = knp.array(B1024_np)
    t_gemm32_np = time_fn(lambda: A1024_np @ B1024_np, iters=10)
    t_gemm32_kl = time_fn(lambda: A1024_kl @ B1024_kl, iters=10)
    results.append(("1024x1024 Float32 GEMM (@)", t_gemm32_np, t_gemm32_kl))

    # 1024x1024 Float64 GEMM
    A1024_64_np = np.random.randn(1024, 1024).astype(np.float64)
    B1024_64_np = np.random.randn(1024, 1024).astype(np.float64)
    A1024_64_kl = knp.array(A1024_64_np)
    B1024_64_kl = knp.array(B1024_64_np)
    t_gemm64_np = time_fn(lambda: A1024_64_np @ B1024_64_np, iters=5)
    t_gemm64_kl = time_fn(lambda: A1024_64_kl @ B1024_64_kl, iters=5)
    results.append(("1024x1024 Float64 GEMM (@)", t_gemm64_np, t_gemm64_kl))

    # 2048x2048 Float32 GEMM
    A2048_np = np.random.randn(2048, 2048).astype(np.float32)
    B2048_np = np.random.randn(2048, 2048).astype(np.float32)
    A2048_kl = knp.array(A2048_np)
    B2048_kl = knp.array(B2048_np)
    t_gemm2k_np = time_fn(lambda: A2048_np @ B2048_np, iters=5)
    t_gemm2k_kl = time_fn(lambda: A2048_kl @ B2048_kl, iters=5)
    results.append(("2048x2048 Float32 GEMM (@)", t_gemm2k_np, t_gemm2k_kl))

    # Batched GEMM (bmm): (16, 128, 128) @ (16, 128, 128)
    b_A_np = np.random.randn(16, 128, 128).astype(np.float64)
    b_B_np = np.random.randn(16, 128, 128).astype(np.float64)
    b_A_kl = knp.array(b_A_np)
    b_B_kl = knp.array(b_B_np)
    t_bmm_np = time_fn(lambda: b_A_np @ b_B_np, iters=10)
    t_bmm_kl = time_fn(lambda: b_A_kl @ b_B_kl, iters=10)
    results.append(("Batched GEMM (16x128x128)", t_bmm_np, t_bmm_kl))

    # Cholesky Decomposition: 1000x1000 SPD matrix
    M_spd = np.random.randn(1000, 1000)
    SPD_np = M_spd @ M_spd.T + 1000 * np.eye(1000)
    SPD_kl = knp.array(SPD_np)
    t_chol_np = time_fn(lambda: np.linalg.cholesky(SPD_np), iters=5)
    t_chol_kl = time_fn(lambda: knp.linalg.cholesky(SPD_kl), iters=5)
    results.append(("1000x1000 Cholesky Factorization", t_chol_np, t_chol_kl))

    # QR Decomposition: 1000x500
    M_qr_np = np.random.randn(1000, 500).astype(np.float64)
    M_qr_kl = knp.array(M_qr_np)
    t_qr_np = time_fn(lambda: np.linalg.qr(M_qr_np, mode="reduced"), iters=5)
    t_qr_kl = time_fn(lambda: knp.linalg.qr(M_qr_kl, mode="reduced"), iters=5)
    results.append(("1000x500 QR Decomposition", t_qr_np, t_qr_kl))

    # Singular Value Decomposition: 500x500
    M_svd_np = np.random.randn(500, 500).astype(np.float64)
    M_svd_kl = knp.array(M_svd_np)
    t_svd_np = time_fn(lambda: np.linalg.svd(M_svd_np, full_matrices=False), iters=5)
    t_svd_kl = time_fn(lambda: knp.linalg.svd(M_svd_kl, full_matrices=False), iters=5)
    results.append(("500x500 SVD Decomposition", t_svd_np, t_svd_kl))

    # Matrix Inversion (inv): 1000x1000
    M_inv_np = np.random.randn(1000, 1000).astype(np.float64) + 10 * np.eye(1000)
    M_inv_kl = knp.array(M_inv_np)
    t_inv_np = time_fn(lambda: np.linalg.inv(M_inv_np), iters=5)
    t_inv_kl = time_fn(lambda: knp.linalg.inv(M_inv_kl), iters=5)
    results.append(("1000x1000 Matrix Inversion (inv)", t_inv_np, t_inv_kl))

    # Linear System Solve (solve): 1000x1000 A x = b
    b_vec_np = np.random.randn(1000).astype(np.float64)
    b_vec_kl = knp.array(b_vec_np)
    t_solve_np = time_fn(lambda: np.linalg.solve(M_inv_np, b_vec_np), iters=5)
    t_solve_kl = time_fn(lambda: knp.linalg.solve(M_inv_kl, b_vec_kl), iters=5)
    results.append(("1000x1000 Linear System Solve", t_solve_np, t_solve_kl))

    # Frobenius & Vector Norm (norm): 10M elements
    t_norm_np = time_fn(lambda: np.linalg.norm(x_np), iters=10)
    t_norm_kl = time_fn(lambda: knp.linalg.norm(x_kl), iters=10)
    results.append(("10M Float64 Euclidean Norm", t_norm_np, t_norm_kl))

    # Print Formatted Table
    print("\n" + "=" * 90)
    print(f"{'Benchmark Target':<38} | {'NumPy Latency':<16} | {'OpenKL Latency':<16} | {'Speedup':<10}")
    print("-" * 90)
    for name, t_np, t_kl in results:
        ratio = t_np / t_kl if t_kl > 0 else 1.0
        unit = "ns" if "ns" in name else "ms"
        ratio_str = f"{ratio:.2f}x" if ratio >= 1.0 else f"0.{int(ratio*100):02d}x"
        status = "⚡ FASTER" if ratio > 1.05 else ("≈ PARITY" if ratio >= 0.95 else "SLOWER")
        print(f"{name:<38} | {t_np:>10.3f} {unit:<3} | {t_kl:>10.3f} {unit:<3} | {ratio_str:>7} ({status})")
    print("=" * 90 + "\n")

if __name__ == "__main__":
    main()
