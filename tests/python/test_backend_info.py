"""
Phase 70: CPU-Only Fallback & Accelerator Inspection Tests.
"""
import os
import sys
import pytest
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../python")))
import openkl as okl


def test_backend_info_contract():
    info = okl.backend_info()
    assert isinstance(info, dict)
    assert "active_backend" in info
    assert info["active_backend"] in ("Metal", "CUDA", "HIP", "CPU")
    assert "cpu_simd" in info
    assert info["cpu_simd"] is True
    assert "device_info" in info
    assert isinstance(info["device_info"], str)


def test_explicit_cpu_execution():
    # Force device="cpu"
    s_cpu = okl.Series(np.array([10.0, 20.0, 30.0, 40.0]), device="cpu")
    assert "CPU" in str(s_cpu.device) or s_cpu.device == okl.DeviceType.CPU
    
    # Reductions on CPU must execute accurately
    assert s_cpu.sum() == 100.0
    assert s_cpu.mean() == 25.0
    assert s_cpu.min() == 10.0
    assert s_cpu.max() == 40.0
    
    # Arithmetic on CPU
    s_res = s_cpu + 5.0
    np.testing.assert_allclose(s_res.to_numpy(), [15.0, 25.0, 35.0, 45.0])


def test_cpu_fallback_dataframe():
    df_cpu = okl.DataFrame({
        "a": np.array([1.0, 2.0, 3.0]),
        "b": np.array([10.0, 20.0, 30.0])
    }, device="cpu")
    
    assert len(df_cpu) == 3
    sub = df_cpu[df_cpu["a"] > 1.0]
    assert len(sub) == 2
    np.testing.assert_array_equal(sub["a"].to_numpy(), [2.0, 3.0])
