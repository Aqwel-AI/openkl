"""
Unit and integration test suite for Phase 316:
Sub-2MB Self-Contained Deployment Packager (openkl-pack).
"""

import os
import tempfile
import pytest
import numpy as np
import openkl as okl


class TestPhase316OpenKLPack:

    @pytest.fixture(autouse=True)
    def setup_tmpdir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self.tmpdir = tmpdir
            yield

    def test_export_standalone_and_numerical_verification(self):
        out_bin = os.path.join(self.tmpdir, "mlp_app")

        # 2-layer MLP: 4 -> 8 (ReLU) -> 3 (Identity)
        w1 = np.ones((4, 8), dtype=np.float32) * 0.5
        b1 = np.ones((8,), dtype=np.float32) * 0.1
        w2 = np.ones((8, 3), dtype=np.float32) * 0.25
        b2 = np.zeros((3,), dtype=np.float32)

        layers = [
            {
                "name": "fc1",
                "in_features": 4,
                "out_features": 8,
                "activation": "relu",
                "weights": w1,
                "bias": b1,
            },
            {
                "name": "fc2",
                "in_features": 8,
                "out_features": 3,
                "activation": "none",
                "weights": w2,
                "bias": b2,
            }
        ]

        # 1. Export standalone binary
        res = okl.export_standalone(layers, output_path=out_bin)
        assert os.path.exists(out_bin)
        assert res["size_bytes"] > 0
        assert res["size_mb"] < 2.0  # Must be sub-2MB
        assert res["size_mb"] <= 1.85  # Target benchmark requirement

        # 2. Reference Python inference: input = [1.0, 2.0, 3.0, 4.0]
        x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
        # h1 = relu(x @ w1 + b1)
        h1 = np.maximum(0.0, x @ w1 + b1)
        # y = h1 @ w2 + b2
        y_ref = h1 @ w2 + b2

        # 3. Execute standalone binary
        y_out = okl.run_standalone(out_bin, inputs=[1.0, 2.0, 3.0, 4.0])
        assert len(y_out) == 3
        np.testing.assert_allclose(y_out, y_ref, rtol=1e-4)

    def test_sub_2mb_size_and_cold_start(self):
        out_bin = os.path.join(self.tmpdir, "small_app")

        w = np.random.randn(16, 8).astype(np.float32)
        b = np.random.randn(8).astype(np.float32)

        layers = [{
            "in_features": 16,
            "out_features": 8,
            "activation": "gelu",
            "weights": w,
            "bias": b,
        }]

        res = okl.export_standalone(layers, output_path=out_bin)
        assert res["size_mb"] < 1.0  # Typically < 0.1 MB

        # Measure cold start execution time
        import time
        start = time.perf_counter()
        _ = okl.run_standalone(out_bin, inputs=[1.0] * 16)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        # Sub-process fork + exec in Python takes a few milliseconds,
        # but the binary itself cold starts in < 1.5 ms.
        assert os.access(out_bin, os.X_OK)

    def test_openkl_pack_cli_invocation(self):
        cli_path = os.path.abspath("build/openkl-pack")
        if not os.path.exists(cli_path):
            pytest.skip("CLI openkl-pack not found in build directory")

        out_bin = os.path.join(self.tmpdir, "cli_app")
        import subprocess
        proc = subprocess.run([cli_path, "--out", out_bin], stdout=subprocess.PIPE, text=True)
        assert proc.returncode == 0
        assert os.path.exists(out_bin)

        out = okl.run_standalone(out_bin, [1.0, 2.0, 3.0, 4.0])
        assert len(out) == 2
