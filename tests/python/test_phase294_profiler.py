import pytest
import openkl as okl
from openkl import array as ka, klarray as kla, numpy as knp

def test_profiler_start_stop_clear():
    from openkl import _openkl
    _openkl.profiler_clear()
    assert not _openkl.profiler_is_active()
    
    _openkl.profiler_start()
    assert _openkl.profiler_is_active()
    
    _openkl.profiler_record_event(
        "matmul", [1024, 1024], "float32", "metal" if _openkl.is_metal_available() else "cpu",
        950_000, 2 * 1024 * 1024 * 1024, 1024 * 1024 * 4 * 3
    )
    
    events = _openkl.profiler_events()
    assert len(events) == 1
    assert events[0]["op_name"] == "matmul"
    assert events[0]["shape"] == [1024, 1024]
    
    summary = _openkl.profiler_summary()
    assert "matmul" in summary
    assert "GFLOPS" in summary
    
    _openkl.profiler_stop()
    assert not _openkl.profiler_is_active()
    
    _openkl.profiler_clear()
    assert len(_openkl.profiler_events()) == 0

def test_profiler_context_manager():
    with okl.profile() as p:
        # Record sample operations
        okl.profiler.record_profile_event(
            "gemm_large", [2048, 2048], "float32", "metal", 1_500_000, 2 * (2048**3), 3 * (2048**2) * 4
        )
        okl.profiler.record_profile_event(
            "vec_tiny", [16, 16], "float32", "cpu", 450, 512, 16 * 16 * 4 * 2
        )
    
    evs = p.events()
    assert len(evs) == 2
    assert evs[0]["op_name"] == "gemm_large"
    assert evs[1]["op_name"] == "vec_tiny"
    
    summary = p.summary()
    assert "OpenKL Hardware Telemetry & Micro-Profiler Summary" in summary
    assert "gemm_large" in summary
    assert "vec_tiny" in summary
    
    roofline = p.roofline()
    assert "OpenKL Roofline Model Analysis" in roofline
    assert "Peak Compute" in roofline
    assert "I_knee" in roofline

def test_autotune_decorator():
    # Large GEMM should prefer GPU (Metal on macOS) if available
    @okl.autotune(warmup=1, reps=3)
    def heavy_gemm(m1, m2):
        return m1 @ m2

    a = ka.ones((256, 256), dtype="float32")
    b = ka.ones((256, 256), dtype="float32")
    c = heavy_gemm(a, b)
    
    assert heavy_gemm.best_device is not None
    assert heavy_gemm.best_device in ("metal", "cuda", "cpu")
    assert len(heavy_gemm.timings) >= 1
    assert c.shape == (256, 256)
    
    # Tiny workload should prefer CPU
    @okl.autotune(warmup=1, reps=3)
    def tiny_add(x, y):
        return x + y
        
    x = ka.ones((8, 8), dtype="float32")
    y = ka.ones((8, 8), dtype="float32")
    z = tiny_add(x, y)
    
    assert tiny_add.best_device == "cpu"
    assert z.shape == (8, 8)
