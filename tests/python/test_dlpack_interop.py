"""
Test Suite for Native DLPack Zero-Copy Interoperability Bridge (v2.1+).
Validates bidirectional zero-copy exchange across OpenKL NDArray, Series, DataFrame,
PyTorch, and NumPy 2.x via standard Python Array API DLPack protocols.
"""

import pytest
import numpy as np
import openkl as okl
import openkl.numpy as knp

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_dlpack_ndarray_to_torch_and_back():
    dtypes = [
        ("float32", torch.float32),
        ("float64", torch.float64),
        ("int32", torch.int32),
        ("int64", torch.int64),
        ("bool", torch.bool),
    ]
    for knp_dt, torch_dt in dtypes:
        if knp_dt == "bool":
            vals = [True, False, True, True]
        else:
            vals = [10, 20, 30, 40]

        arr = knp.array(vals, dtype=knp_dt)
        t = torch.from_dlpack(arr)

        assert t.dtype == torch_dt
        assert t.shape == (4,)
        if knp_dt == "bool":
            assert torch.equal(t, torch.tensor(vals, dtype=torch_dt))
        else:
            assert torch.allclose(t.float(), torch.tensor(vals, dtype=torch.float32))

        # Round-trip back to OpenKL
        arr_back = knp.from_dlpack(t)
        assert arr_back.dtype == knp_dt
        assert arr_back.shape == (4,)
        assert np.array_equal(arr_back.to_numpy(), np.array(vals, dtype=knp_dt if knp_dt != "bool" else bool))


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_dlpack_multidimensional_shapes():
    # 2D Matrix
    orig_2d = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    arr_2d = knp.array(orig_2d, dtype="float32")
    t_2d = torch.from_dlpack(arr_2d)
    assert t_2d.shape == (2, 3)
    assert torch.allclose(t_2d, torch.tensor(orig_2d, dtype=torch.float32))

    # 3D Tensor
    orig_3d = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    arr_3d = knp.array(orig_3d)
    t_3d = torch.from_dlpack(arr_3d)
    assert t_3d.shape == (2, 3, 4)
    assert np.allclose(t_3d.numpy(), orig_3d)

    # Import 3D from PyTorch
    t_torch = torch.randn(3, 4, 5, dtype=torch.float64)
    arr_imported = knp.from_dlpack(t_torch)
    assert arr_imported.shape == (3, 4, 5)
    assert arr_imported.dtype == "float64"
    assert np.allclose(arr_imported.to_numpy(), t_torch.numpy())


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_dlpack_true_zero_copy_mutation():
    # Verify in-place PyTorch mutation modifies underlying OpenKL array
    arr = knp.array([10.0, 20.0, 30.0, 40.0], dtype="float32")
    t = torch.from_dlpack(arr)

    # Mutate in PyTorch
    t[1] = 9999.0
    t[3] = -8888.0

    # Read in OpenKL
    np_view = arr.to_numpy()
    assert np_view[1] == 9999.0
    assert np_view[3] == -8888.0

    # Mutate in OpenKL
    arr[0] = 1234.0
    assert t[0].item() == 1234.0


def test_dlpack_numpy_interop():
    # Export OpenKL array to NumPy via DLPack
    arr = knp.array([1.5, 3.0, 4.5, 6.0], dtype="float64")
    np_arr = np.from_dlpack(arr)
    assert np_arr.shape == (4,)
    assert np.allclose(np_arr, np.array([1.5, 3.0, 4.5, 6.0]))

    # Import NumPy array to OpenKL via DLPack
    orig = np.array([[10, 20], [30, 40]], dtype=np.int64)
    arr_from_np = knp.from_dlpack(orig)
    assert arr_from_np.shape == (2, 2)
    assert arr_from_np.dtype == "int64"
    assert np.array_equal(arr_from_np.to_numpy(), orig)


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_dlpack_series_and_dataframe():
    # Series -> PyTorch
    s = okl.Series([100.0, 200.0, 300.0, 400.0])
    t_s = torch.from_dlpack(s)
    assert t_s.shape == (4,)
    assert torch.allclose(t_s, torch.tensor([100.0, 200.0, 300.0, 400.0], dtype=torch.float32))

    # DataFrame -> PyTorch
    df = okl.DataFrame({
        "feat1": [1.0, 2.0, 3.0],
        "feat2": [4.0, 5.0, 6.0]
    })
    t_df = torch.from_dlpack(df)
    assert t_df.shape == (3, 2)
    assert torch.allclose(t_df, torch.tensor([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], dtype=torch.float32))


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_dlpack_convenience_methods():
    arr = knp.array([1.0, 2.0, 3.0], dtype="float32")

    # to_torch() and from_torch()
    t = arr.to_torch()
    assert isinstance(t, torch.Tensor)
    assert torch.allclose(t, torch.tensor([1.0, 2.0, 3.0]))

    arr_back = knp.from_torch(t)
    assert isinstance(arr_back, knp.NDArray)
    assert np.allclose(arr_back.to_numpy(), np.array([1.0, 2.0, 3.0]))

    # __dlpack_device__
    dev = arr.__dlpack_device__()
    assert isinstance(dev, tuple) and len(dev) == 2
    assert dev[0] == 1  # kDLCPU


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed")
def test_dlpack_lifecycle_and_gc():
    # Verify that memory remains valid when Python objects go out of scope
    def create_tensor():
        local_arr = knp.array([5.0, 15.0, 25.0], dtype="float32")
        return torch.from_dlpack(local_arr)

    t = create_tensor()
    import gc
    gc.collect()

    # The memory underlying t should still be perfectly accessible
    assert torch.allclose(t, torch.tensor([5.0, 15.0, 25.0]))
