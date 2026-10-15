import pytest
import math
import numpy as np
import openkl.numpy as knp
from openkl.ndarray import NDArray

def test_phase_171_amx_coprocessor_kernels():
    """Phase 171: Apple Matrix Coprocessor (AMX) ISA and Accelerate GEMM."""
    is_avail = knp.linalg.amx_is_available()
    assert isinstance(is_avail, bool)

    a_np = np.random.randn(32, 32).astype(np.float32)
    b_np = np.random.randn(32, 32).astype(np.float32)

    a = knp.array(a_np)
    b = knp.array(b_np)

    c = knp.linalg.amx_matmul(a, b)
    c_np = a_np @ b_np

    np.testing.assert_allclose(c.to_numpy(), c_np, rtol=1e-4, atol=1e-4)

def test_phase_172_wmma_tensor_core_kernels():
    """Phase 172: NVIDIA CUDA WMMA Tensor Core 16x16x16 tile fragments."""
    is_avail = knp.linalg.wmma_is_available()
    assert isinstance(is_avail, bool)

    # Multiples of 16 and non-multiples to test edge tiles
    for M, K, N in [(32, 32, 32), (48, 64, 32), (25, 33, 19)]:
        a_np = np.random.randn(M, K).astype(np.float32)
        b_np = np.random.randn(K, N).astype(np.float32)

        a = knp.array(a_np)
        b = knp.array(b_np)

        c = knp.linalg.wmma_gemm(a, b)
        c_np = a_np @ b_np

        np.testing.assert_allclose(c.to_numpy(), c_np, rtol=1e-4, atol=1e-4)

def test_phase_173_fma_register_tiled_gemm():
    """Phase 173: Fused Multiply-Add (FMA) register-tiled CPU micro-kernels."""
    for M, K, N in [(64, 64, 64), (73, 51, 67)]:
        a_np = np.random.randn(M, K).astype(np.float32)
        b_np = np.random.randn(K, N).astype(np.float32)

        a = knp.array(a_np)
        b = knp.array(b_np)

        c1 = knp.linalg.fma_gemm(a, b)
        c2 = a.fma_gemm(b)
        c_np = a_np @ b_np

        np.testing.assert_allclose(c1.to_numpy(), c_np, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(c2.to_numpy(), c_np, rtol=1e-4, atol=1e-4)

def test_phase_174_cache_oblivious_morton_tiling():
    """Phase 174: Cache-Oblivious Morton (Z-order space-filling curve) recursive GEMM."""
    for M, K, N in [(64, 64, 64), (50, 40, 30)]:
        a_np = np.random.randn(M, K).astype(np.float32)
        b_np = np.random.randn(K, N).astype(np.float32)

        a = knp.array(a_np)
        b = knp.array(b_np)

        c1 = knp.linalg.morton_gemm(a, b, leaf_threshold=16)
        c2 = a.morton_gemm(b, leaf_threshold=8)
        c_np = a_np @ b_np

        np.testing.assert_allclose(c1.to_numpy(), c_np, rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(c2.to_numpy(), c_np, rtol=1e-4, atol=1e-4)

def test_phase_175_quantized_q_gemm():
    """Phase 175: Quantized GEMM (Q-GEMM) with 8-bit integer dot products & INT32 accumulation."""
    a_int = np.random.randint(-120, 120, size=(16, 24), dtype=np.int8)
    b_int = np.random.randint(-120, 120, size=(24, 16), dtype=np.int8)
    bias_np = np.random.randn(16).astype(np.float32)

    a = knp.array(a_int, dtype="int8")
    b = knp.array(b_int, dtype="int8")
    bias = knp.array(bias_np)

    scale_a = 0.05
    scale_b = 0.02

    c = knp.linalg.q_gemm(a, b, scale_a=scale_a, scale_b=scale_b, bias=bias)

    expected_acc = (a_int.astype(np.int32) @ b_int.astype(np.int32)).astype(np.float32)
    expected = expected_acc * (scale_a * scale_b) + bias_np

    np.testing.assert_allclose(c.to_numpy(), expected, rtol=1e-4, atol=1e-4)

def test_phase_176_async_double_buffered_gemm():
    """Phase 176: Asynchronous double-buffered pipelined GEMM."""
    M, K, N = 128, 64, 128
    a_np = np.random.randn(M, K).astype(np.float32)
    b_np = np.random.randn(K, N).astype(np.float32)

    a = knp.array(a_np)
    b = knp.array(b_np)

    c = knp.linalg.async_double_buffered_gemm(a, b, num_buffers=4)
    c_np = a_np @ b_np

    np.testing.assert_allclose(c.to_numpy(), c_np, rtol=1e-4, atol=1e-4)

def test_phase_177_randomized_svd_and_fast_pca():
    """Phase 177: Batched Randomized SVD & Fast PCA."""
    M, N, k = 60, 40, 6
    # Construct rank-k dominant matrix
    u_true, _ = np.linalg.qr(np.random.randn(M, k))
    vh_true, _ = np.linalg.qr(np.random.randn(N, k))
    vh_true = vh_true.T
    s_true = np.linspace(10.0, 1.0, k)
    a_np = (u_true * s_true) @ vh_true + 0.01 * np.random.randn(M, N)

    a = knp.array(a_np, dtype="float64")
    u, s, vh = knp.linalg.randomized_svd(a, k=k, n_iter=3, seed=42)

    assert u.shape == (M, k)
    assert s.shape == (k,)
    assert vh.shape == (k, N)

    # Reconstructed low-rank approximation error
    u_np = u.to_numpy()
    s_np = s.to_numpy()
    vh_np = vh.to_numpy()
    a_approx = (u_np * s_np) @ vh_np
    rel_error = np.linalg.norm(a_np - a_approx) / np.linalg.norm(a_np)
    assert rel_error < 0.1

    # Fast PCA
    comps, ev = knp.linalg.fast_pca(a, n_components=4, n_iter=3, seed=42)
    assert comps.shape == (4, N)
    assert ev.shape == (4,)
    ev_np = ev.to_numpy()
    # Explained variance should be descending
    assert np.all(ev_np[:-1] >= ev_np[1:])

def test_phase_178_im2col_and_col2im_convolution():
    """Phase 178: High-performance im2col & col2im convolution lowerers."""
    N, C, H, W = 2, 3, 8, 8
    kh, kw = 3, 3
    stride = 1
    padding = 1

    x_np = np.random.randn(N, C, H, W).astype(np.float32)
    x = knp.array(x_np)

    cols = knp.linalg.im2col(x, kernel_size=(kh, kw), stride=stride, padding=padding)
    out_h = (H + 2 * padding - kh) // stride + 1
    out_w = (W + 2 * padding - kw) // stride + 1
    assert cols.shape == (N * out_h * out_w, C * kh * kw)

    # GEMM convolution with random filter weights
    C_out = 4
    w_np = np.random.randn(C_out, C * kh * kw).astype(np.float32)
    w = knp.array(w_np)

    # Conv output as GEMM: cols @ w.T -> (N * out_h * out_w, C_out)
    y_cols = cols @ w.T
    assert y_cols.shape == (N * out_h * out_w, C_out)

    # col2im gradient accumulation
    reconstructed = knp.linalg.col2im(cols, output_shape=(N, C, H, W), kernel_size=(kh, kw), stride=stride, padding=padding)
    assert reconstructed.shape == (N, C, H, W)

def test_phase_179_tensordot_arbitrary_contractions():
    """Phase 179: Arbitrary rank tensor contraction engine."""
    # 1. 2D x 2D default axes=2 (equivalent to Frobenius inner product)
    a_np = np.random.randn(3, 4).astype(np.float32)
    b_np = np.random.randn(3, 4).astype(np.float32)
    a = knp.array(a_np)
    b = knp.array(b_np)

    res = knp.tensordot(a, b, axes=2)
    res_np = np.tensordot(a_np, b_np, axes=2)
    np.testing.assert_allclose(res.to_numpy(), res_np, rtol=1e-4, atol=1e-4)

    # 2. 3D x 2D matrix multiplication along contracted axis
    a_3d = np.random.randn(2, 3, 4).astype(np.float32)
    b_2d = np.random.randn(4, 5).astype(np.float32)
    t_a = knp.array(a_3d)
    t_b = knp.array(b_2d)

    res = t_a.tensordot(t_b, axes=1)
    res_np = np.tensordot(a_3d, b_2d, axes=1)
    assert res.shape == res_np.shape
    np.testing.assert_allclose(res.to_numpy(), res_np, rtol=1e-4, atol=1e-4)

    # 3. Custom axis pairs: contract a's axis (1, 2) with b's axis (0, 1)
    a_4d = np.random.randn(2, 4, 3, 5).astype(np.float32)
    b_3d = np.random.randn(4, 3, 6).astype(np.float32)
    t_a4 = knp.array(a_4d)
    t_b3 = knp.array(b_3d)

    res_custom = knp.tensordot(t_a4, t_b3, axes=([1, 2], [0, 1]))
    res_custom_np = np.tensordot(a_4d, b_3d, axes=([1, 2], [0, 1]))
    assert res_custom.shape == res_custom_np.shape
    np.testing.assert_allclose(res_custom.to_numpy(), res_custom_np, rtol=1e-4, atol=1e-4)

def test_phase_180_fused_epilogue_activation_gemm():
    """Phase 180: Fused bias-add and activation GEMMs (ReLU, GELU, SiLU, Sigmoid, Tanh, LeakyReLU)."""
    M, K, N = 16, 20, 16
    a_np = np.random.randn(M, K).astype(np.float32)
    b_np = np.random.randn(K, N).astype(np.float32)
    bias_np = np.random.randn(N).astype(np.float32)

    a = knp.array(a_np)
    b = knp.array(b_np)
    bias = knp.array(bias_np)

    linear_np = a_np @ b_np + bias_np

    # ReLU
    c_relu = knp.linalg.matmul_act(a, b, bias=bias, activation="relu")
    expected_relu = np.maximum(0.0, linear_np)
    np.testing.assert_allclose(c_relu.to_numpy(), expected_relu, rtol=1e-4, atol=1e-4)

    # GELU
    c_gelu = a.matmul_act(b, bias=bias, activation="gelu")
    sqrt_2_pi = math.sqrt(2.0 / math.pi)
    inner = sqrt_2_pi * (linear_np + 0.044715 * (linear_np ** 3))
    expected_gelu = 0.5 * linear_np * (1.0 + np.tanh(inner))
    np.testing.assert_allclose(c_gelu.to_numpy(), expected_gelu, rtol=1e-3, atol=1e-3)

    # SiLU / Swish
    c_silu = knp.linalg.matmul_act(a, b, bias=bias, activation="silu")
    expected_silu = linear_np / (1.0 + np.exp(-linear_np))
    np.testing.assert_allclose(c_silu.to_numpy(), expected_silu, rtol=1e-3, atol=1e-3)

    # Sigmoid
    c_sig = knp.linalg.matmul_act(a, b, bias=bias, activation="sigmoid")
    expected_sig = 1.0 / (1.0 + np.exp(-linear_np))
    np.testing.assert_allclose(c_sig.to_numpy(), expected_sig, rtol=1e-3, atol=1e-3)

    # Tanh
    c_tanh = knp.linalg.matmul_act(a, b, bias=bias, activation="tanh")
    expected_tanh = np.tanh(linear_np)
    np.testing.assert_allclose(c_tanh.to_numpy(), expected_tanh, rtol=1e-3, atol=1e-3)

    # LeakyReLU
    c_lrelu = knp.linalg.matmul_act(a, b, bias=bias, activation="leaky_relu", alpha=0.1)
    expected_lrelu = np.where(linear_np > 0, linear_np, 0.1 * linear_np)
    np.testing.assert_allclose(c_lrelu.to_numpy(), expected_lrelu, rtol=1e-3, atol=1e-3)
