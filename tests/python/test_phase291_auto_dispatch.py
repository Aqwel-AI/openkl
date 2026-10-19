"""
Unit tests for Phase 291: Adaptive Workload Thresholding & Auto Device Dispatch (TSK-291).
"""

import pytest
import openkl as okl
from openkl import array as ka
import openkl.klarray as kla

def test_auto_device_routing():
    with okl.device("auto"):
        assert okl.get_device() == "auto"

        # 1. Micro-arrays (N < 1024) must stay on CPU
        small_1 = okl.zeros((8, 8))       # 64 elements
        small_2 = okl.ones((30, 30))      # 900 elements
        small_arr = okl.array([1.0, 2.0, 3.0, 4.0]) # 4 elements

        assert small_1.device == "CPU"
        assert small_2.device == "CPU"
        assert small_arr.device == "CPU"

        # 2. Large arrays (N >= 1024) must route to accelerator if available
        large_1 = okl.zeros((32, 32))     # 1024 elements
        large_2 = okl.ones((512, 512))    # 262,144 elements
        large_arr = okl.array(list(range(2048))) # 2048 elements

        if okl.is_metal_available():
            assert large_1.device == "Metal"
            assert large_2.device == "Metal"
            assert large_arr.device == "Metal"
        elif okl.is_cuda_available():
            assert large_1.device == "CUDA"
            assert large_2.device == "CUDA"
            assert large_arr.device == "CUDA"
        else:
            assert large_1.device == "CPU"

def test_threshold_configuration():
    okl.reset_device_thresholds()
    thresholds = okl.get_device_thresholds()
    assert thresholds["elementwise"] == 65536
    assert thresholds["reduction"] == 16384
    assert thresholds["gemm"] == 262144
    assert thresholds["allocation"] == 1024

    with okl.device("auto"):
        # Lower allocation threshold to 50
        okl.set_device_thresholds(allocation=50)
        t_updated = okl.get_device_thresholds()
        assert t_updated["allocation"] == 50

        # An 8x8 array (64 elements) should now route to GPU
        arr = okl.zeros((8, 8))
        if okl.is_metal_available():
            assert arr.device == "Metal"

        # Reset back
        okl.reset_device_thresholds()
        t_reset = okl.get_device_thresholds()
        assert t_reset["allocation"] == 1024

        # Same 8x8 array should now route to CPU
        arr_cpu = okl.zeros((8, 8))
        assert arr_cpu.device == "CPU"

def test_scoped_auto_context():
    okl.set_device("cpu")
    assert okl.get_device() == "cpu"

    with ka.device("auto"):
        s = ka.zeros((10, 10))
        assert s.device == "CPU"
        l = ka.zeros((100, 100))
        if okl.is_metal_available():
            assert l.device == "Metal"

    assert okl.get_device() == "cpu"

    with kla.device("auto"):
        s2 = kla.ones((5, 5))
        assert s2.device == "CPU"
        l2 = kla.ones((64, 64))
        if okl.is_metal_available():
            assert l2.device == "Metal"

    assert okl.get_device() == "cpu"
