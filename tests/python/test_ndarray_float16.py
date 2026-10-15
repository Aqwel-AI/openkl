"""
Test Suite for Native Float16 (fp16) Hardware-Accelerated Vector Engine.
Validates half-precision array creation, buffer protocol, vector arithmetic,
type promotion, reductions, and DLPack zero-copy tensor exchange with PyTorch.
"""

import pytest
import numpy as np
import openkl.numpy as knp

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def test_float16_creation_and_properties():
    data = [1.5, 2.5, -3.5, 4.0]
    arr = knp.array(data, dtype="float16")
    
    assert arr.dtype == "float16"
    assert arr.shape == (4,)
    assert arr.itemsize == 2
    assert arr.nbytes == 8
    
    py_list = arr.tolist()
    assert len(py_list) == 4
    for orig, val in zip(data, py_list):
        assert abs(orig - val) < 1e-3


def test_float16_multidimensional():
    matrix = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    arr = knp.array(matrix, dtype="float16")
    
    assert arr.dtype == "float16"
    assert arr.shape == (2, 3)
    assert arr.itemsize == 2
    assert arr.nbytes == 12
    assert arr.tolist() == matrix


def test_float16_zeros_ones():
    z = knp.zeros((3, 4), dtype="float16")
    assert z.dtype == "float16"
    assert z.shape == (3, 4)
    assert z.nbytes == 24
    assert all(all(v == 0.0 for v in row) for row in z.tolist())

    o = knp.ones((2, 2), dtype="float16")
    assert o.dtype == "float16"
    assert o.shape == (2, 2)
    assert o.nbytes == 8
    assert all(all(v == 1.0 for v in row) for row in o.tolist())


def test_float16_vector_arithmetic():
    a = knp.array([1.5, 2.5, 3.5], dtype="float16")
    b = knp.array([0.5, 1.5, 2.5], dtype="float16")

    # Addition
    c_add = a + b
    assert c_add.dtype == "float16"
    assert np.allclose(c_add.tolist(), [2.0, 4.0, 6.0])

    # Subtraction
    c_sub = a - b
    assert c_sub.dtype == "float16"
    assert np.allclose(c_sub.tolist(), [1.0, 1.0, 1.0])

    # Multiplication
    c_mul = a * b
    assert c_mul.dtype == "float16"
    assert np.allclose(c_mul.tolist(), [0.75, 3.75, 8.75])

    # Division
    c_div = a / b
    assert c_div.dtype == "float16"
    assert np.allclose(c_div.tolist(), [3.0, 2.5 / 1.5, 3.5 / 2.5], rtol=1e-2)


def test_float16_type_promotion():
    a = knp.array([1.5, 2.5], dtype="float16")
    b = knp.array([1.0, 2.0], dtype="float32")
    c = knp.array([1.0, 2.0], dtype="float64")

    # fp16 + fp32 -> fp32
    res_f32 = a + b
    assert res_f32.dtype == "float32"
    assert np.allclose(res_f32.tolist(), [2.5, 4.5])

    # fp16 + fp64 -> fp64
    res_f64 = a + c
    assert res_f64.dtype == "float64"
    assert np.allclose(res_f64.tolist(), [2.5, 4.5])


def test_float16_astype_casting():
    a = knp.array([1.5, 2.5, 3.5], dtype="float16")
    
    # Cast to float32
    f32 = a.astype("float32")
    assert f32.dtype == "float32"
    assert np.allclose(f32.tolist(), [1.5, 2.5, 3.5])

    # Cast from float32 to float16
    f16 = f32.astype("float16")
    assert f16.dtype == "float16"
    assert np.allclose(f16.tolist(), [1.5, 2.5, 3.5])


def test_float16_reductions():
    a = knp.array([1.5, 2.5, 3.5, 4.5], dtype="float16")
    
    # sum
    s = a.sum().tolist()
    assert abs(s[0] - 12.0) < 1e-3

    # mean
    m = a.mean().tolist()
    assert abs(m[0] - 3.0) < 1e-3

    # min / max
    mn = a.min().tolist()
    mx = a.max().tolist()
    assert abs(mn[0] - 1.5) < 1e-3
    assert abs(mx[0] - 4.5) < 1e-3


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_float16_dlpack_pytorch_roundtrip():
    data = [1.5, -2.5, 3.25, 4.75]
    arr = knp.array(data, dtype="float16")

    # OpenKL -> PyTorch via DLPack
    t = torch.from_dlpack(arr)
    assert t.dtype == torch.float16
    assert t.shape == (4,)
    assert torch.allclose(t, torch.tensor(data, dtype=torch.float16))

    # PyTorch -> OpenKL via DLPack
    arr_back = knp.NDArray.from_torch(t)
    assert arr_back.dtype == "float16"
    assert arr_back.shape == (4,)
    assert np.allclose(arr_back.tolist(), data, rtol=1e-2)
