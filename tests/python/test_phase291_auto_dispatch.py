"""
Unit tests for Phase 291: Adaptive Workload Thresholding & Auto Device Dispatch (TSK-291).
"""

import pytest
import openkl as okl
from openkl import array as ka
import openkl.klarray as kla

@pytest.fixture(autouse=True)
def restore_dispatch_state():
    previous_device = okl.get_device()
    previous_thresholds = okl.get_device_thresholds()
    try:
        yield
    finally:
        okl.set_device_thresholds(**previous_thresholds)
        okl.set_device(previous_device)


def expected_accelerator():
    for backend, label in (("metal", "Metal"), ("cuda", "CUDA"), ("hip", "HIP")):
        if getattr(okl, "is_" + backend + "_available")():
            return label
    return "CPU"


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
        large_1 = okl.zeros((32, 32), dtype="float32")
        large_2 = okl.ones((512, 512), dtype="float32")
        large_arr = okl.array(list(range(2048)), dtype="int32")
        assert large_1.device == expected_accelerator()
        assert large_2.device == expected_accelerator()
        assert large_arr.device == expected_accelerator()
        # Default Float64 and Int64 creation remain on CPU under Auto policy.
        assert okl.zeros((32, 32), dtype="float64").device == "CPU"
        assert okl.array(list(range(2048)), dtype="int64").device == "CPU"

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
        arr = okl.zeros((8, 8), dtype="float32")
        assert arr.device == expected_accelerator()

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
        l = ka.zeros((100, 100), dtype="float32")
        assert l.device == expected_accelerator()

    assert okl.get_device() == "cpu"

    with kla.device("auto"):
        s2 = kla.ones((5, 5))
        assert s2.device == "CPU"
        l2 = kla.ones((64, 64), dtype="float32")
        assert l2.device == expected_accelerator()

    assert okl.get_device() == "cpu"
