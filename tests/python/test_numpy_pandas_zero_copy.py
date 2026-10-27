"""Test Suite for Zero-Copy Bi-Directional Integration with NumPy and Pandas.

Verifies that OpenKL NDArray, Series, and DataFrame share the exact underlying
memory pointers with standard NumPy ndarrays and Pandas DataFrames without copying.
"""

import numpy as np
import pytest
import openkl as okl
import pandas as pd


def test_ndarray_numpy_zero_copy_bidirectional():
    """Verify OpenKL NDArray <-> NumPy array pointer equality and in-place mutation."""
    # 1. OpenKL -> NumPy
    kl_arr = okl.array(np.arange(16, dtype=np.float32))
    np_view = kl_arr.to_numpy()
    assert kl_arr.data_ptr == np_view.__array_interface__["data"][0]

    np_view[5] = 1234.5
    assert float(kl_arr[5]) == 1234.5

    # 2. NumPy -> OpenKL
    np_raw = np.linspace(1.0, 10.0, 10, dtype=np.float32)
    kl_from_np = okl.array(np_raw, copy=False)
    assert np_raw.__array_interface__["data"][0] == kl_from_np.data_ptr

    np_raw[0] = 999.0
    assert float(kl_from_np[0]) == 999.0


def test_series_numpy_and_pandas_zero_copy():
    """Verify OpenKL Series shares identical physical buffer with NumPy and Pandas."""
    s = okl.Series([10.0, 20.0, 30.0, 40.0], dtype=np.float32, name="test_col")

    # 1. Series -> NumPy
    np_arr = s.to_numpy()
    assert s._col.data_ptr() == np_arr.__array_interface__["data"][0]
    np_arr[2] = 888.0
    assert float(s[2]) == 888.0

    # 2. Series -> Pandas
    pd_s = s.to_pandas()
    assert s._col.data_ptr() == pd_s.values.__array_interface__["data"][0]
    pd_s.iloc[1] = 777.0
    assert float(s[1]) == 777.0


def test_dataframe_pandas_zero_copy():
    """Verify OpenKL DataFrame columns share pointers with Pandas DataFrame columns."""
    df_kl = okl.DataFrame({
        "col1": okl.Series([1.0, 2.0, 3.0], dtype=np.float32),
        "col2": okl.Series([10.0, 20.0, 30.0], dtype=np.float32),
    })

    df_pd = df_kl.to_pandas()
    for col in ["col1", "col2"]:
        assert df_kl[col]._col.data_ptr() == df_pd[col].values.__array_interface__["data"][0]

    # Mutate in Pandas DataFrame
    df_pd.iloc[0, 0] = 555.0
    assert float(df_kl["col1"][0]) == 555.0


def test_dataframe_tensor_view_roundtrip_zero_copy():
    """Verify Phase 301 Tabular-Tensor Bridge 2D zero-copy view."""
    tensor = okl.ones((20, 5), dtype=np.float32, order="F")
    df = tensor.to_dataframe_view(columns=[f"c_{i}" for i in range(5)])
    tensor_view = df.to_tensor_view()

    assert tensor.data_ptr == tensor_view.data_ptr
    tensor_view[0, 0] = 999.0
    assert float(df["c_0"][0]) == 999.0
