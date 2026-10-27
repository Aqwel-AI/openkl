"""Synthesis Verification Suite for Track W: Mathematical Determinism, Hardware Traps & Native Telemetry."""

import pytest
import numpy as np
import concurrent.futures
import openkl as okl


def test_track_w_synthesis_reproducible_pipeline_with_watchpoints():
    """Verify combined pipeline: Philox generation -> Bit-Exact GEMM -> Watchpoint monitoring -> ANSI Heatmap."""
    # 1. Deterministic PRNG generation
    A = okl.fill_uniform_random(count=256, seed=4242).reshape(16, 16)
    B = okl.fill_uniform_random(count=256, seed=8484).reshape(16, 16)

    with okl.bit_exact():
        with okl.nan_watchpoint(abort_on_nan=True):
            # 2. Strict bit-exact GEMM
            C = okl.deterministic_gemm(A, B)

            # 3. Check for anomalies
            report = okl.inspect_tensor(C, op_name="bit_exact_gemm")
            assert not report["has_violation"]

            # 4. Bit-exact SHA256 digest
            digest = okl.sha256_digest(C)
            assert len(digest) == 64

            # 5. Terminal ANSI visualization
            vis_str = okl.show(C, mode="heatmap", max_rows=8, max_cols=8, use_color=True)
            assert "[OpenKL Tensor Heatmap: 16 x 16" in vis_str


def test_track_w_synthesis_fault_injection_and_isolation():
    """Verify that injected NaNs are isolated and reported accurately while other threads remain deterministic."""
    def worker_task(thread_id: int):
        data = okl.fill_uniform_random(count=100, seed=1000 + thread_id)
        if thread_id == 3:
            # Deliberately corrupt thread 3
            data = data.copy()
            data[50] = np.nan

        with okl.nan_watchpoint(abort_on_nan=False):
            report = okl.inspect_tensor(data, op_name=f"thread_worker_{thread_id}")
            if thread_id == 3:
                assert report["has_violation"]
                assert report["offending_index"] == 50
                return "corrupted_caught"
            else:
                assert not report["has_violation"]
                return okl.sha256_digest(data)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(worker_task, range(8)))

    assert results[3] == "corrupted_caught"
    # Thread 0 and any identical seeds produce deterministic hashes
    assert results[0] != results[1]


def test_track_w_synthesis_webgpu_payload_and_stats():
    """Verify telemetry packaging and WebGPU export under determinism."""
    vec = okl.fill_uniform_random(count=1024, seed=777)
    stats = okl.viz.compute_stats(vec)

    assert 0.0 <= stats["min_val"] <= 0.1
    assert 0.9 <= stats["max_val"] <= 1.0
    assert 0.45 <= stats["mean_val"] <= 0.55

    html = okl.explore(vec.reshape(32, 32), title="Synthesis Diagnostic Explorer")
    assert "Synthesis Diagnostic Explorer" in html
    assert "const rows = 32;" in html
    assert "const cols = 32;" in html
