"""
Tests for openkl.klarray, openkl.array (ka), and global device placement (CPU / GPU).
"""

import pytest
import openkl as okl
import openkl.klarray as kla
import openkl.array as ka_mod
from openkl import array as ka

def test_klarray_basic_operations():
    # Array creation
    a = kla.array([1.0, 2.0, 3.0, 4.0])
    assert a.shape == (4,)
    assert a.dtype == "float64"

    z = kla.zeros((3, 3))
    assert z.shape == (3, 3)
    assert z.sum().item() == 0.0

    o = kla.ones((2, 4))
    assert o.shape == (2, 4)
    assert o.sum().item() == 8.0

    r = kla.arange(0, 10, 2)
    assert r.shape == (5,)

    # Math and LinAlg
    e = kla.exp(a)
    assert e.shape == (4,)

    m1 = kla.ones((2, 2))
    m2 = kla.ones((2, 2))
    mm = kla.matmul(m1, m2)
    assert mm.shape == (2, 2)
    assert mm[0, 0].item() == 2.0

    # Submodules
    rnd = kla.random.rand(4, 4)
    assert rnd.shape == (4, 4)

def test_array_as_callable_and_namespace():
    # 1. Direct function call via 'from openkl import array as ka'
    arr1 = ka([10, 20, 30])
    assert isinstance(arr1, okl.NDArray)
    assert arr1.shape == (3,)

    # 2. Namespace attribute access on 'ka'
    arr2 = ka.zeros((4, 4))
    assert arr2.shape == (4, 4)
    assert arr2.sum().item() == 0.0

    arr3 = ka.ones((2, 3))
    assert arr3.shape == (2, 3)

    # 3. Import openkl.array as ka_mod
    arr4 = ka_mod([1.5, 2.5])
    assert arr4.shape == (2,)
    arr5 = ka_mod.eye(3) if hasattr(ka_mod, "eye") else ka_mod.ones((3, 3))
    assert arr5.shape == (3, 3)

def test_global_device_management():
    # Default device is cpu
    okl.set_device("cpu")
    assert okl.get_device() == "cpu"
    a_cpu = okl.array([1, 2, 3])
    assert a_cpu.device == "CPU"

    # Set device to gpu
    okl.set_device("gpu")
    assert okl.get_device() == "gpu"
    a_gpu = okl.array([1, 2, 3])
    # On macOS / Apple Silicon, "gpu" maps to Metal
    if okl.is_metal_available():
        assert a_gpu.device == "Metal"

    # Scoped device context manager
    with okl.device("cpu"):
        assert okl.get_device() == "cpu"
        a_ctx = okl.zeros((2, 2))
        assert a_ctx.device == "CPU"

    # Device automatically restored
    assert okl.get_device() == "gpu"
    a_restored = okl.ones((2, 2))
    if okl.is_metal_available():
        assert a_restored.device == "Metal"

    # Reset to cpu for subsequent tests
    okl.set_device("cpu")
    assert okl.get_device() == "cpu"

    # Error on invalid device
    with pytest.raises(ValueError):
        okl.set_device("non_existent_accelerator")

def test_ka_and_kla_device_context():
    # Context manager available on ka and kla directly
    okl.set_device("cpu")
    with ka.device("gpu"):
        g1 = ka.zeros((2, 2))
        if okl.is_metal_available():
            assert g1.device == "Metal"

    with kla.device("gpu"):
        g2 = kla.ones((2, 2))
        if okl.is_metal_available():
            assert g2.device == "Metal"

    assert okl.get_device() == "cpu"
