"""
Unit tests for Phase 311: 1.58-bit Ternary BitNet GEMM Kernels (Track U, TSK-311).
Validates bit-packing/unpacking for {-1, 0, +1} ternary weights, multiplication-free
GEMM against FP32 reference, scaling and bias, quantize-and-pack pipeline,
BitNetLinear module, and hardware telemetry.
"""

import numpy as np
import pytest
import openkl as okl
from openkl import array as ka


class TestPhase311BitNetTernary:

    def setup_method(self):
        okl.reset_bitnet_stats()

    def teardown_method(self):
        okl.reset_bitnet_stats()

    def test_pack_unpack_exact_fidelity_1d_and_2d(self):
        np.random.seed(42)

        # 1. 1D array
        vals_1d = np.random.choice([-1.0, 0.0, 1.0], size=256).astype(np.float32)
        packed_1d = okl.pack_ternary(vals_1d)
        assert packed_1d.size == 64  # 256 / 4 = 64 bytes
        unpacked_1d = okl.unpack_ternary(packed_1d, [256])
        np.testing.assert_array_equal(unpacked_1d.to_numpy(), vals_1d)

        # 2. 2D array [K=64, N=32]
        vals_2d = np.random.choice([-1.0, 0.0, 1.0], size=(64, 32)).astype(np.float32)
        packed_2d = okl.pack_ternary(vals_2d)
        # Packed shape: [N=32, (K+3)/4 = 16] -> 512 bytes
        assert list(packed_2d.shape) == [32, 16]
        assert packed_2d.size == 32 * 16
        unpacked_2d = okl.unpack_ternary(packed_2d, [64, 32])
        np.testing.assert_array_equal(unpacked_2d.to_numpy(), vals_2d)

        # 3. Non-multiple of 4 shape [K=67, N=17]
        vals_odd = np.random.choice([-1.0, 0.0, 1.0], size=(67, 17)).astype(np.float32)
        packed_odd = okl.pack_ternary(vals_odd)
        unpacked_odd = okl.unpack_ternary(packed_odd, [67, 17])
        np.testing.assert_array_equal(unpacked_odd.to_numpy(), vals_odd)

    def test_multiplication_free_gemm_vs_fp32_reference(self):
        np.random.seed(123)
        M, K, N = 8, 128, 64

        X_np = np.random.randn(M, K).astype(np.float32)
        W_np = np.random.choice([-1.0, 0.0, 1.0], size=(K, N)).astype(np.float32)

        # Reference standard float multiplication: Y = X @ W
        Y_ref = X_np @ W_np

        # BitNet packed multiplication-free GEMM
        W_packed = okl.pack_ternary(W_np)
        Y_bitnet = okl.bitnet_gemm(X_np, W_packed, K=K, N=N)

        assert list(Y_bitnet.shape) == [M, N]
        np.testing.assert_allclose(Y_bitnet.to_numpy(), Y_ref, rtol=1e-5, atol=1e-5)

    def test_gemm_with_scale_and_bias(self):
        np.random.seed(456)
        M, K, N = 4, 64, 32
        scale = 0.35

        X_np = np.random.randn(M, K).astype(np.float32)
        W_np = np.random.choice([-1.0, 0.0, 1.0], size=(K, N)).astype(np.float32)
        bias_np = np.random.randn(N).astype(np.float32)

        Y_ref = (X_np @ W_np) * scale + bias_np

        W_packed = okl.pack_ternary(W_np)
        Y_bitnet = okl.bitnet_gemm(X_np, W_packed, K=K, N=N, scale=scale, bias=bias_np)

        np.testing.assert_allclose(Y_bitnet.to_numpy(), Y_ref, rtol=1e-5, atol=1e-5)

    def test_quantize_and_pack_pipeline(self):
        np.random.seed(789)
        K, N = 100, 50

        # Arbitrary continuous float weights
        float_W = np.random.randn(K, N).astype(np.float32) * 2.0
        packed, gamma = okl.quantize_bitnet(float_W)

        assert gamma > 0.0
        # Expected gamma = mean(|W|)
        expected_gamma = np.mean(np.abs(float_W))
        assert np.isclose(gamma, expected_gamma, atol=1e-5)

        # Unpack and verify elements are in {-1, 0, +1}
        unpacked = okl.unpack_ternary(packed, [K, N]).to_numpy()
        unique_vals = np.unique(unpacked)
        for u in unique_vals:
            assert u in [-1.0, 0.0, 1.0]

        # Test inference with quantized weights
        X = np.random.randn(2, K).astype(np.float32)
        out = okl.bitnet_gemm(X, packed, K=K, N=N, scale=gamma)
        assert list(out.shape) == [2, N]

    def test_bitnet_linear_layer(self):
        np.random.seed(999)
        in_features, out_features = 128, 64
        batch_size = 5

        # 1. Direct instantiation
        layer = okl.BitNetLinear(in_features, out_features, bias=True)
        X = okl.array(np.random.randn(batch_size, in_features).astype(np.float32))
        Y = layer(X)
        assert list(Y.shape) == [batch_size, out_features]

        # 2. Factory from float
        float_W = np.random.randn(in_features, out_features).astype(np.float32)
        bias = np.ones(out_features, dtype=np.float32) * 0.5
        layer_float = okl.BitNetLinear.from_float(float_W, bias=bias)
        Y_f = layer_float(X)
        assert list(Y_f.shape) == [batch_size, out_features]

    def test_telemetry_stats(self):
        X = np.random.randn(10, 64).astype(np.float32)
        W = np.random.choice([-1.0, 0.0, 1.0], size=(64, 32)).astype(np.float32)
        W_p = okl.pack_ternary(W)

        _ = okl.bitnet_gemm(X, W_p, K=64, N=32)
        _ = okl.bitnet_gemm(X, W_p, K=64, N=32)

        stats = okl.get_bitnet_stats()
        assert stats["total_gemm_calls"] == 2
        assert stats["total_flops_eliminated"] == 2 * (10 * 64 * 32)
        assert stats["avg_latency_us"] > 0.0
