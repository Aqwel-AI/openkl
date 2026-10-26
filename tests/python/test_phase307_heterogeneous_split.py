"""
Unit tests for Phase 307: Simultaneous Heterogeneous CPU + GPU Split-Execution Grid (Track T, TSK-307).
Validates dynamic workload tile partitioning, simultaneous co-execution, asynchronous fence synchronization,
and dynamic alpha calibration.
"""

import pytest
import numpy as np
import openkl as okl
from openkl import array as ka

class TestPhase307HeterogeneousSplit:

    def setup_method(self):
        okl.set_device("cpu")
        okl.reset_split_stats()
        okl.set_split_ratio(0.70)
        okl.set_auto_calibrate(True)

    def teardown_method(self):
        okl.set_device("cpu")
        okl.reset_split_stats()

    def test_heterogeneous_device_setting_and_context_manager(self):
        # 1. Direct device setting
        okl.set_device("heterogeneous_split")
        assert okl.get_device() == "heterogeneous_split"

        # 2. Aliases supported: 'split', 'hetero_split', 'heterogeneous'
        okl.set_device("split")
        assert okl.get_device() == "heterogeneous_split"

        okl.set_device("hetero_split")
        assert okl.get_device() == "heterogeneous_split"

        # 3. Context manager isolation
        okl.set_device("cpu")
        assert okl.get_device() == "cpu"
        with okl.device("heterogeneous_split"):
            assert okl.get_device() == "heterogeneous_split"
        assert okl.get_device() == "cpu"

    def test_tile_splitter_geometry_1d_2d_3d(self):
        # 1D Split: 1,000,000 elements with 70% GPU ratio
        s1d = okl.heterogeneous_split_1d(1_000_000, 0.70)
        assert s1d["total"] == 1_000_000
        assert s1d["gpu_start"] == 0
        assert s1d["gpu_count"] == 700_000
        assert s1d["cpu_start"] == 700_000
        assert s1d["cpu_count"] == 300_000
        assert s1d["gpu_count"] + s1d["cpu_count"] == 1_000_000

        # 2D Split: Matrix rows=2048, cols=1024 with 60% GPU ratio
        s2d = okl.heterogeneous_split_2d(2048, 1024, 0.60)
        assert s2d["total_rows"] == 2048
        assert s2d["cols"] == 1024
        assert s2d["gpu_row_start"] == 0
        assert s2d["gpu_row_count"] == int(round(2048 * 0.60))
        assert s2d["cpu_row_start"] == s2d["gpu_row_count"]
        assert s2d["gpu_row_count"] + s2d["cpu_row_count"] == 2048

        # 3D Split: Batches=64, rows=128, cols=128 with 50% GPU ratio
        s3d = okl.heterogeneous_split_3d(64, 128, 128, 0.50)
        assert s3d["total_batches"] == 64
        assert s3d["gpu_batch_start"] == 0
        assert s3d["gpu_batch_count"] == 32
        assert s3d["cpu_batch_start"] == 32
        assert s3d["cpu_batch_count"] == 32

        # Boundary conditions
        s_zero = okl.heterogeneous_split_1d(0, 0.70)
        assert s_zero["total"] == 0 and s_zero["gpu_count"] == 0 and s_zero["cpu_count"] == 0

        s_cpu_all = okl.heterogeneous_split_1d(500, 0.0)
        assert s_cpu_all["gpu_count"] == 0 and s_cpu_all["cpu_count"] == 500

        s_gpu_all = okl.heterogeneous_split_1d(500, 1.0)
        assert s_gpu_all["gpu_count"] == 500 and s_gpu_all["cpu_count"] == 0

    def test_heterogeneous_split_matmul_accuracy(self):
        # Test square and non-square matrix multiplications
        test_shapes = [
            (128, 128, 128),
            (256, 192, 128),
            (512, 256, 512),
        ]

        for M, K, N in test_shapes:
            np.random.seed(42)
            np_a = np.random.uniform(-1.0, 1.0, size=(M, K)).astype(np.float32)
            np_b = np.random.uniform(-1.0, 1.0, size=(K, N)).astype(np.float32)
            with np.errstate(all='ignore'):
                np_expected = np_a @ np_b

            ka_a = ka(np_a)
            ka_b = ka(np_b)

            # Explicit split execution
            out_split = okl.heterogeneous_split_matmul(ka_a, ka_b, 0.65)
            np_actual = out_split.to_numpy()

            assert np_actual.shape == (M, N)
            np.testing.assert_allclose(np_actual, np_expected, rtol=1e-3, atol=1e-3)

        # Verify telemetry statistics were recorded
        stats = okl.get_split_stats()
        assert stats["total_split_ops"] >= len(test_shapes)
        assert stats["gemm_split_ops"] >= len(test_shapes)
        assert stats["total_elements_gpu"] > 0
        assert stats["total_elements_cpu"] > 0

    def test_heterogeneous_split_binary_and_unary_ops(self):
        N = 100_000
        np.random.seed(123)
        np_x = np.random.uniform(1.0, 10.0, size=N).astype(np.float32)
        np_y = np.random.uniform(1.0, 5.0, size=N).astype(np.float32)

        ka_x = ka(np_x)
        ka_y = ka(np_y)

        # 1. Addition
        out_add = okl.heterogeneous_split_binary(ka_x, ka_y, "add", 0.70)
        np.testing.assert_allclose(out_add.to_numpy(), np_x + np_y, rtol=1e-4, atol=1e-4)

        # 2. Subtraction
        out_sub = okl.heterogeneous_split_binary(ka_x, ka_y, "sub", 0.70)
        np.testing.assert_allclose(out_sub.to_numpy(), np_x - np_y, rtol=1e-4, atol=1e-4)

        # 3. Multiplication
        out_mul = okl.heterogeneous_split_binary(ka_x, ka_y, "mul", 0.70)
        np.testing.assert_allclose(out_mul.to_numpy(), np_x * np_y, rtol=1e-4, atol=1e-4)

        # 4. Division
        out_div = okl.heterogeneous_split_binary(ka_x, ka_y, "div", 0.70)
        np.testing.assert_allclose(out_div.to_numpy(), np_x / np_y, rtol=1e-4, atol=1e-4)

        # 5. Unary Sqrt
        out_sqrt = okl.heterogeneous_split_unary(ka_x, "sqrt", 0.70)
        np.testing.assert_allclose(out_sqrt.to_numpy(), np.sqrt(np_x), rtol=1e-4, atol=1e-4)

    def test_heterogeneous_split_reduction(self):
        N = 200_000
        np.random.seed(99)
        np_arr = np.random.randn(N).astype(np.float32)
        ka_arr = ka(np_arr)

        expected_sum = float(np.sum(np_arr))
        actual_sum = okl.heterogeneous_split_reduction(ka_arr, "sum", 0.75)

        assert abs(actual_sum - expected_sum) < 1.0  # Floating-point sum precision tolerance

    def test_dynamic_alpha_calibration(self):
        # Test explicit split ratio getter/setter
        okl.set_split_ratio(0.55)
        assert abs(okl.get_split_ratio() - 0.55) < 1e-5

        # Test warmup calibration
        calibrated_alpha = okl.calibrate_split_ratio(warmup_m=256, warmup_k=256, warmup_n=256)
        assert 0.10 <= calibrated_alpha <= 0.90
        assert abs(okl.get_split_ratio() - calibrated_alpha) < 1e-5

        # Test auto-calibration toggle
        okl.set_auto_calibrate(False)
        assert okl.is_auto_calibrate() is False
        okl.set_auto_calibrate(True)
        assert okl.is_auto_calibrate() is True

    def test_end_to_end_ndarray_heterogeneous_split_device(self):
        # Test full seamless integration through okl.set_device('heterogeneous_split')
        with okl.device("heterogeneous_split"):
            a = ka([[1.0, 2.0], [3.0, 4.0]])
            b = ka([[5.0, 6.0], [7.0, 8.0]])

            # Matmul in split mode
            c_matmul = a @ b
            np.testing.assert_allclose(c_matmul.to_numpy(), np.array([[19.0, 22.0], [43.0, 50.0]]))

            # Elementwise addition in split mode
            c_add = a + b
            np.testing.assert_allclose(c_add.to_numpy(), np.array([[6.0, 8.0], [10.0, 12.0]]))

            # Elementwise subtraction in split mode
            c_sub = b - a
            np.testing.assert_allclose(c_sub.to_numpy(), np.array([[4.0, 4.0], [4.0, 4.0]]))

            # Reduction sum in split mode
            s = c_add.sum().item()
            assert abs(s - 36.0) < 1e-4
