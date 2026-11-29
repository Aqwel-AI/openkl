import pytest
import numpy as np
import tempfile
import os
import openkl as okl

try:
    import polars as pl
    HAS_POLARS = True
except ImportError:
    HAS_POLARS = False

try:
    import pandas as pd
    HAS_POLARS_OR_PANDAS = True
except ImportError:
    HAS_POLARS_OR_PANDAS = False


def test_interop_polars_dataframe():
    if not HAS_POLARS:
        pytest.skip("polars not installed")

    df = okl.DataFrame({
        "a": [1, 2, 3, 4, 5],
        "b": [10.5, 20.5, 30.5, 40.5, 50.5],
        "c": ["apple", "banana", "cherry", "date", "fig"]
    })

    # Export to Polars
    pl_df = df.to_polars()
    assert isinstance(pl_df, pl.DataFrame)
    assert pl_df.shape == (5, 3)
    assert pl_df["a"].to_list() == [1, 2, 3, 4, 5]
    assert pl_df["b"].to_list() == [10.5, 20.5, 30.5, 40.5, 50.5]
    assert pl_df["c"].to_list() == ["apple", "banana", "cherry", "date", "fig"]

    # Import back from Polars
    okl_df = okl.from_polars(pl_df)
    assert isinstance(okl_df, okl.DataFrame)
    assert len(okl_df) == 5
    assert okl_df.columns == ["a", "b", "c"]
    assert okl_df["a"].to_list() == [1, 2, 3, 4, 5]
    assert okl_df["b"].to_list() == [10.5, 20.5, 30.5, 40.5, 50.5]
    assert okl_df["c"].to_list() == ["apple", "banana", "cherry", "date", "fig"]


def test_interop_pandas_dataframe():
    df = okl.DataFrame({
        "id": [101, 102, 103],
        "val": [3.14, 2.71, 1.41],
        "tag": ["x", "y", "z"]
    })

    # Export to Pandas
    pd_df = df.to_pandas()
    assert isinstance(pd_df, pd.DataFrame)
    assert len(pd_df) == 3
    assert list(pd_df["id"]) == [101, 102, 103]
    np.testing.assert_allclose(pd_df["val"], [3.14, 2.71, 1.41], rtol=1e-5)
    assert list(pd_df["tag"]) == ["x", "y", "z"]

    # Import back from Pandas
    okl_df = okl.from_pandas(pd_df)
    assert isinstance(okl_df, okl.DataFrame)
    assert len(okl_df) == 3
    assert okl_df.columns == ["id", "val", "tag"]
    assert okl_df["id"].to_list() == [101, 102, 103]
    np.testing.assert_allclose(okl_df["val"].to_numpy(), [3.14, 2.71, 1.41], rtol=1e-5)
    assert okl_df["tag"].to_list() == ["x", "y", "z"]


def test_interop_series():
    s = okl.Series([10, 20, 30, 40], name="numbers")

    if HAS_POLARS:
        pl_s = s.to_polars()
        assert isinstance(pl_s, pl.Series)
        assert pl_s.name == "numbers"
        assert pl_s.to_list() == [10, 20, 30, 40]

    pd_s = s.to_pandas()
    assert isinstance(pd_s, pd.Series)
    assert pd_s.name == "numbers"
    assert list(pd_s) == [10, 20, 30, 40]


def test_interop_ipc_serialization():
    df = okl.DataFrame({
        "col_int": [1, 2, 3, 4],
        "col_float": [1.1, 2.2, 3.3, 4.4],
        "col_str": ["cat", "dog", "bird", "fish"]
    })

    # In-memory byte serialization
    ipc_bytes = okl.to_ipc(df)
    assert isinstance(ipc_bytes, bytes)
    assert len(ipc_bytes) > 0

    restored = okl.read_ipc(ipc_bytes)
    assert len(restored) == 4
    assert restored.columns == ["col_int", "col_float", "col_str"]
    assert restored["col_int"].to_list() == [1, 2, 3, 4]
    np.testing.assert_allclose(restored["col_float"].to_numpy(), [1.1, 2.2, 3.3, 4.4])
    assert restored["col_str"].to_list() == ["cat", "dog", "bird", "fish"]

    # File-based IPC serialization
    with tempfile.NamedTemporaryFile(suffix=".okip", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        df.to_ipc(tmp_path)
        file_df = okl.read_ipc(tmp_path)
        assert len(file_df) == 4
        assert file_df.columns == ["col_int", "col_float", "col_str"]
        assert file_df["col_str"].to_list() == ["cat", "dog", "bird", "fish"]
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def test_interop_feather_serialization():
    df = okl.DataFrame({
        "k": [1, 2, 3],
        "v": [100.0, 200.0, 300.0]
    })

    with tempfile.NamedTemporaryFile(suffix=".feather", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        df.to_feather(tmp_path)
        restored = okl.read_feather(tmp_path)
        assert len(restored) == 3
        assert restored.columns == ["k", "v"]
        assert restored["k"].to_list() == [1, 2, 3]
        np.testing.assert_allclose(restored["v"].to_numpy(), [100.0, 200.0, 300.0])
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
