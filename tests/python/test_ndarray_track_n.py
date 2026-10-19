"""
Test Suite for OpenKL Track N: Advanced Low-Bit Quantization & Weight-Only Kernels (Phases 271–275).

Validates:
- Phase 271: Activation-Aware Weight Quantization (AWQ)
- Phase 272: Generalized Post-Training Quantization (GPTQ)
- Phase 273: SmoothQuant W8A8 Transformation & INT8 GEMM
- Phase 274: Bit-Packing & Fused Low-Bit GEMV Micro-Kernels (INT4 / INT3 / INT2)
- Phase 275: Quantized Model Loader, Archive & QuantizedLinear Serving Layer
"""

import pytest
import numpy as np
import openkl as okl
from openkl.ndarray import NDArray
import openkl.numpy as knp
import openkl.quant as quant
import openkl.nn as nn


# ============================================================================
# Phase 271: AWQ (Activation-Aware Weight Quantization)
# ============================================================================

def test_awq_profiling_and_scales():
    B, K = 32, 64
    np.random.seed(42)
    # Channel 5 is a salient outlier with 10x magnitude
    X_np = np.random.randn(B, K).astype(np.float32)
    X_np[:, 5] *= 10.0
    X = knp.array(X_np)

    s_X = quant.awq_profile_activations(X, top_k_ratio=0.05)
    assert s_X.shape == (K,)
    s_X_np = s_X.to_numpy()
    assert s_X_np[5] > 5.0 * np.mean(s_X_np)

    # Compute AWQ protection scales
    M = 128
    W = knp.array(np.random.randn(M, K).astype(np.float32))
    scales = quant.awq_compute_scale_factors(W, s_X, alpha=0.5, group_size=32)
    assert scales.shape == (K,)
    scales_np = scales.to_numpy()
    assert scales_np[5] > 1.0


def test_awq_quantize_layer():
    M, K = 64, 128
    np.random.seed(42)
    W_np = np.random.randn(M, K).astype(np.float32)
    X_calib_np = np.random.randn(16, K).astype(np.float32)

    W = knp.array(W_np)
    X_calib = knp.array(X_calib_np)

    res = quant.awq_quantize_layer(W, X_calib, bits=4, group_size=32, alpha=0.5)
    assert isinstance(res, quant.AWQQuantResult)
    assert res.bits == 4
    assert res.group_size == 32
    assert res.in_features == K
    assert res.out_features == M

    # In INT4: 2 values per byte -> packed shape [M, K // 2]
    assert res.qweight.shape == (M, K // 2)
    # Scales shape: [M, num_groups] = [64, 4]
    assert res.scales.shape == (M, K // 32)
    assert res.zeros.shape == (M, K // 32)


# ============================================================================
# Phase 272: GPTQ (Generalized Post-Training Quantization)
# ============================================================================

def test_gptq_hessian_and_inversion():
    B, K = 128, 32
    np.random.seed(42)
    X_np = np.random.randn(B, K).astype(np.float32)
    X = knp.array(X_np)

    H = quant.gptq_compute_hessian(X)
    assert H.shape == (K, K)
    H_np = H.to_numpy()

    # Hessian must be symmetric: H == H^T
    np.testing.assert_allclose(H_np, H_np.T, rtol=1e-4, atol=1e-4)
    # Diagonal must be positive
    assert np.all(np.diag(H_np) > 0)

    # Invert with damping
    H_inv = quant.gptq_invert_hessian(H, damping=0.01)
    assert H_inv.shape == (K, K)
    H_inv_np = H_inv.to_numpy()
    np.testing.assert_allclose(H_inv_np, H_inv_np.T, rtol=1e-4, atol=1e-4)
    assert np.all(np.diag(H_inv_np) > 0)


def test_gptq_quantize_layer():
    M, K = 32, 64
    np.random.seed(42)
    W_np = np.random.randn(M, K).astype(np.float32)
    X_calib_np = np.random.randn(64, K).astype(np.float32)

    W = knp.array(W_np)
    X_calib = knp.array(X_calib_np)

    res = quant.gptq_quantize_layer(W, X_calib, bits=4, group_size=32, damping=0.01)
    assert isinstance(res, quant.GPTQQuantResult)
    assert res.bits == 4
    assert res.group_size == 32
    assert res.qweight.shape == (M, K // 2)
    assert res.scales.shape == (M, K // 32)


# ============================================================================
# Phase 273: SmoothQuant (Outlier Migration & W8A8 GEMM)
# ============================================================================

def test_smoothquant_transform():
    B, M, K = 8, 16, 32
    np.random.seed(42)
    X_np = np.random.randn(B, K).astype(np.float32)
    W_np = np.random.randn(M, K).astype(np.float32)

    # Synthesize activation outlier
    X_np[:, 3] *= 8.0
    act_max = knp.array(np.max(np.abs(X_np), axis=0))
    weight_max = knp.array(np.max(np.abs(W_np), axis=0))

    scales = quant.smoothquant_compute_scales(act_max, weight_max, alpha=0.5)
    assert scales.shape == (K,)

    X = knp.array(X_np)
    W = knp.array(W_np)
    X_sm, W_sm = quant.smoothquant_transform(X, W, scales)

    # Invariant: X_sm @ W_sm^T == X @ W^T
    Y_orig = X_np @ W_np.T
    Y_smooth = X_sm.to_numpy() @ W_sm.to_numpy().T
    np.testing.assert_allclose(Y_smooth, Y_orig, rtol=1e-4, atol=1e-4)


def test_smoothquant_w8a8_gemm():
    B, M, K = 4, 8, 16
    np.random.seed(42)
    X_np = np.random.uniform(-1.0, 1.0, size=(B, K)).astype(np.float32)
    W_np = np.random.uniform(-0.5, 0.5, size=(M, K)).astype(np.float32)

    X = knp.array(X_np)
    W = knp.array(W_np)

    X_int8, x_scale = quant.quantize_int8_per_tensor(X)
    W_int8, w_scales = quant.quantize_int8_per_channel(W)

    assert X_int8.dtype == "int8"
    assert W_int8.dtype == "int8"
    assert w_scales.shape == (M,)

    Y_w8a8 = quant.w8a8_gemm(X_int8, W_int8, x_scale, w_scales)
    assert Y_w8a8.shape == (B, M)

    Y_ref = X_np @ W_np.T
    # W8A8 quantization error should be within reasonable bound (cos sim > 0.98)
    diff = np.linalg.norm(Y_w8a8.to_numpy() - Y_ref) / np.linalg.norm(Y_ref)
    assert diff < 0.15


# ============================================================================
# Phase 274: Multi-Bit Packing & GEMV Micro-Kernels (INT4 / INT3 / INT2)
# ============================================================================

def test_packing_unpacking_roundtrip():
    M, K = 8, 32
    np.random.seed(42)

    # 1. INT4 Roundtrip [0..15]
    vals4 = np.random.randint(0, 16, size=(M, K), dtype=np.int8)
    t4 = knp.array(vals4)
    packed4 = quant.pack_int4(t4)
    assert packed4.shape == (M, K // 2)
    unpacked4 = quant.unpack_int4(packed4, K)
    np.testing.assert_array_equal(unpacked4.to_numpy(), vals4)

    # 2. INT2 Roundtrip [0..3]
    vals2 = np.random.randint(0, 4, size=(M, K), dtype=np.int8)
    t2 = knp.array(vals2)
    packed2 = quant.pack_int2(t2)
    assert packed2.shape == (M, K // 4)
    unpacked2 = quant.unpack_int2(packed2, K)
    np.testing.assert_array_equal(unpacked2.to_numpy(), vals2)

    # 3. INT3 Roundtrip [0..7]
    vals3 = np.random.randint(0, 8, size=(M, K), dtype=np.int8)
    t3 = knp.array(vals3)
    packed3 = quant.pack_int3(t3)
    unpacked3 = quant.unpack_int3(packed3, K)
    np.testing.assert_array_equal(unpacked3.to_numpy(), vals3)


def test_fused_gemv_micro_kernels():
    M, K = 32, 128
    np.random.seed(42)

    x = knp.array(np.random.randn(K).astype(np.float32))
    scales = knp.array(np.ones((M, K // 32), dtype=np.float32) * 0.1)
    zeros = knp.array(np.zeros((M, K // 32), dtype=np.float32))
    bias = knp.array(np.zeros(M, dtype=np.float32))

    # INT4 GEMV
    vals4 = np.random.randint(0, 16, size=(M, K), dtype=np.int8)
    packed4 = quant.pack_int4(knp.array(vals4))
    y4 = quant.gemv_int4(x, packed4, scales, zeros, group_size=32, bias=bias)
    assert y4.shape == (M,)

    # INT3 GEMV
    vals3 = np.random.randint(0, 8, size=(M, K), dtype=np.int8)
    packed3 = quant.pack_int3(knp.array(vals3))
    y3 = quant.gemv_int3(x, packed3, scales, zeros, group_size=32, bias=bias)
    assert y3.shape == (M,)

    # INT2 GEMV
    vals2 = np.random.randint(0, 4, size=(M, K), dtype=np.int8)
    packed2 = quant.pack_int2(knp.array(vals2))
    y2 = quant.gemv_int2(x, packed2, scales, zeros, group_size=32, bias=bias)
    assert y2.shape == (M,)

    # Generic lowbit dispatcher
    y_lowbit = quant.gemv_lowbit(x, packed4, scales, zeros, bits=4, group_size=32)
    np.testing.assert_allclose(y_lowbit.to_numpy(), y4.to_numpy(), rtol=1e-5)


# ============================================================================
# Phase 275: Quantized Model Loader & QuantizedLinear Serving Layer
# ============================================================================

def test_quantized_model_archive():
    archive = quant.QuantizedModelArchive()
    assert len(archive) == 0

    weights = quant.QuantizedLinearWeights(
        in_features=64,
        out_features=32,
        bits=4,
        group_size=32,
        method="awq",
    )
    archive.add_layer("model.layers.0.q_proj", weights)
    assert len(archive) == 1
    assert "model.layers.0.q_proj" in archive

    retrieved = archive["model.layers.0.q_proj"]
    assert retrieved.in_features == 64
    assert retrieved.out_features == 32
    assert retrieved.bits == 4
    assert retrieved.method == "awq"


def test_quantized_linear_layer():
    in_features, out_features = 64, 32
    np.random.seed(42)

    float_linear = nn.Linear(in_features, out_features, bias=True)
    calib_data = knp.array(np.random.randn(16, in_features).astype(np.float32))

    # Test AWQ QuantizedLinear
    q_awq = nn.QuantizedLinear.from_float(float_linear, method="awq", calib_data=calib_data, bits=4, group_size=32)
    assert q_awq.in_features == in_features
    assert q_awq.out_features == out_features
    assert q_awq.bits == 4

    # Test GPTQ QuantizedLinear
    q_gptq = nn.QuantizedLinear.from_float(float_linear, method="gptq", calib_data=calib_data, bits=4, group_size=32)
    assert q_gptq.method == "gptq"

    # Forward passes: 1D (token generation), 2D (batch decode / prompt prefill), 3D (transformer sequence)
    x_1d = knp.array(np.random.randn(in_features).astype(np.float32))
    y_1d = q_awq(x_1d)
    assert y_1d.shape == (out_features,)

    x_2d = knp.array(np.random.randn(4, in_features).astype(np.float32))
    y_2d = q_awq(x_2d)
    assert y_2d.shape == (4, out_features)

    x_3d = knp.array(np.random.randn(2, 8, in_features).astype(np.float32))
    y_3d = q_awq(x_3d)
    assert y_3d.shape == (2, 8, out_features)
