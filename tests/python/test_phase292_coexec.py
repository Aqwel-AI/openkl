"""
Unit tests for Phase 292: Zero-Copy Heterogeneous Co-Execution & Cross-Device Operator Fusion (TSK-292).
"""

import pytest
import openkl as okl
from openkl import array as ka
import openkl.klarray as kla

def test_mixed_device_arithmetic():
    a_cpu = ka([1.0, 2.0, 3.0, 4.0], device="cpu")
    b_gpu = ka([10.0, 20.0, 30.0, 40.0], device="gpu")

    assert a_cpu.device == "CPU"
    if okl.is_metal_available():
        assert b_gpu.device == "Metal"

    # Addition: CPU + GPU -> GPU
    c_add = a_cpu + b_gpu
    if okl.is_metal_available():
        assert c_add.device == "Metal"
    assert c_add[0].item() == 11.0
    assert c_add[3].item() == 44.0

    # Subtraction: GPU - CPU -> GPU
    c_sub = b_gpu - a_cpu
    if okl.is_metal_available():
        assert c_sub.device == "Metal"
    assert c_sub[0].item() == 9.0
    assert c_sub[3].item() == 36.0

    # Multiplication: CPU * GPU -> GPU
    c_mul = a_cpu * b_gpu
    if okl.is_metal_available():
        assert c_mul.device == "Metal"
    assert c_mul[0].item() == 10.0
    assert c_mul[1].item() == 40.0

    # Division: GPU / CPU -> GPU
    c_div = b_gpu / a_cpu
    if okl.is_metal_available():
        assert c_div.device == "Metal"
    assert c_div[0].item() == 10.0
    assert c_div[3].item() == 10.0

def test_mixed_device_matmul():
    m_cpu = ka.ones((4, 4), device="cpu")
    m_gpu = ka.ones((4, 4), device="gpu")

    # CPU @ GPU -> GPU
    out1 = m_cpu @ m_gpu
    if okl.is_metal_available():
        assert out1.device == "Metal"
    assert out1[0, 0].item() == 4.0

    # GPU @ CPU -> GPU
    out2 = m_gpu @ m_cpu
    if okl.is_metal_available():
        assert out2.device == "Metal"
    assert out2[0, 0].item() == 4.0

def test_mixed_device_comparisons():
    a_cpu = ka([1, 5, 10], device="cpu")
    b_gpu = ka([2, 5, 8], device="gpu")

    eq = (a_cpu == b_gpu)
    lt = (a_cpu < b_gpu)
    gt = (a_cpu > b_gpu)

    if okl.is_metal_available():
        assert eq.device == "Metal"
        assert lt.device == "Metal"
        assert gt.device == "Metal"

    assert eq[0].item() == 0 and eq[1].item() == 1 and eq[2].item() == 0
    assert lt[0].item() == 1 and lt[1].item() == 0 and lt[2].item() == 0
    assert gt[0].item() == 0 and gt[1].item() == 0 and gt[2].item() == 1

def test_device_promotion_rules():
    from openkl import _openkl
    # CPU + GPU -> GPU (Metal/CUDA)
    gpu_expected = "Metal" if okl.is_metal_available() else ("CUDA" if okl.is_cuda_available() else "CPU")
    assert _openkl.promote_device("cpu", "gpu") == gpu_expected
    assert _openkl.promote_device("gpu", "cpu") == gpu_expected
    assert _openkl.promote_device("cpu", "cpu") == "CPU"
    if okl.is_metal_available():
        assert _openkl.promote_device("metal", "cpu") == "Metal"
        assert _openkl.promote_device("cpu", "metal") == "Metal"

def test_explicit_to_device_roundtrip():
    a = ka.zeros((10, 10), device="cpu")
    assert a.device == "CPU"

    b = a.to_device("gpu")
    if okl.is_metal_available():
        assert b.device == "Metal"

    c = b.to_device("cpu")
    assert c.device == "CPU"
