import pytest
import numpy as np
import pyarrow as pa
import polars as pl
import openkl as kl
from openkl.c_data import to_c_array, from_c_array, to_c_stream, from_c_stream, from_arrow, to_arrow


def test_series_arrow_c_array_numeric():
    s = kl.Series([10.5, 20.5, 30.5, 40.5, 50.5], name="prices")
    
    # 1. PyCapsule export via __arrow_c_array__
    schema_cap, array_cap = s.__arrow_c_array__()
    assert schema_cap is not None
    assert array_cap is not None
    
    # 2. PyArrow native consumption of OpenKL Series PyCapsule
    pa_arr = pa.array(s)
    assert isinstance(pa_arr, (pa.FloatArray, pa.DoubleArray))
    assert len(pa_arr) == 5
    assert np.allclose(pa_arr.to_pylist(), [10.5, 20.5, 30.5, 40.5, 50.5])

    # 3. Round-trip back from PyArrow Array to OpenKL Series
    s_back = kl.Series.from_arrow(pa_arr)
    assert len(s_back) == 5
    assert np.allclose(s_back.to_numpy(), [10.5, 20.5, 30.5, 40.5, 50.5])


def test_series_arrow_c_array_strings():
    s = kl.Series(["alpha", "beta", "gamma", "delta"], name="greek")
    
    # PyArrow consumption
    pa_arr = pa.array(s)
    assert isinstance(pa_arr, pa.StringArray)
    assert pa_arr.to_pylist() == ["alpha", "beta", "gamma", "delta"]
    
    # Round-trip back
    s_back = kl.Series.from_arrow(pa_arr)
    assert len(s_back) == 4
    assert s_back.to_list() == ["alpha", "beta", "gamma", "delta"]


def test_series_arrow_c_array_bool():
    s = kl.Series([True, False, True, True, False], name="flags")
    
    pa_arr = pa.array(s)
    assert isinstance(pa_arr, pa.BooleanArray)
    assert pa_arr.to_pylist() == [True, False, True, True, False]
    
    s_back = kl.Series.from_arrow(pa_arr)
    assert len(s_back) == 5
    assert [bool(x) for x in s_back.to_numpy()] == [True, False, True, True, False]


def test_dataframe_arrow_c_array_record_batch():
    df = kl.DataFrame({
        "id": [1, 2, 3, 4],
        "val": [10.0, 20.0, 30.0, 40.0],
        "label": ["A", "B", "C", "D"]
    })
    
    # PyArrow record_batch via __arrow_c_array__
    batch = pa.record_batch(df)
    assert isinstance(batch, pa.RecordBatch)
    assert batch.num_rows == 4
    assert batch.num_columns == 3
    assert batch.column_names == ["id", "val", "label"]
    assert batch["id"].to_pylist() == [1, 2, 3, 4]
    assert batch["val"].to_pylist() == [10.0, 20.0, 30.0, 40.0]
    assert batch["label"].to_pylist() == ["A", "B", "C", "D"]

    # Round-trip back to OpenKL DataFrame
    df_back = kl.DataFrame.from_arrow(batch)
    assert df_back.shape == (4, 3)
    assert df_back.columns == ["id", "val", "label"]
    assert df_back["id"].to_list() == [1, 2, 3, 4]


def test_dataframe_arrow_c_stream_table():
    df = kl.DataFrame({
        "temp": [98.6, 99.1, 101.4],
        "city": ["Paris", "Tokyo", "London"]
    })
    
    # PyArrow table via __arrow_c_stream__
    pa_tbl = pa.table(df)
    assert isinstance(pa_tbl, pa.Table)
    assert pa_tbl.num_rows == 3
    assert pa_tbl.num_columns == 2
    assert pa_tbl.column_names == ["temp", "city"]
    assert pa_tbl["city"].to_pylist() == ["Paris", "Tokyo", "London"]

    # Round-trip back
    df_back = kl.DataFrame.from_arrow(pa_tbl)
    assert df_back.shape == (3, 2)
    assert df_back.columns == ["temp", "city"]
    assert np.allclose(df_back["temp"].to_numpy(), [98.6, 99.1, 101.4])
    assert df_back["city"].to_list() == ["Paris", "Tokyo", "London"]


def test_polars_interop_via_c_stream():
    df = kl.DataFrame({
        "revenue": [1000.0, 2500.0, 4200.0],
        "quarter": ["Q1", "Q2", "Q3"]
    })
    
    # Polars from_arrow consumes the PyCapsule stream directly
    pl_df = pl.from_arrow(df)
    assert isinstance(pl_df, pl.DataFrame)
    assert pl_df.shape == (3, 2)
    assert pl_df.columns == ["revenue", "quarter"]
    assert pl_df["revenue"].to_list() == [1000.0, 2500.0, 4200.0]
    assert pl_df["quarter"].to_list() == ["Q1", "Q2", "Q3"]

    # OpenKL from Polars via PyCapsule stream
    df_from_pl = kl.DataFrame.from_arrow(pl_df)
    assert df_from_pl.shape == (3, 2)
    assert df_from_pl.columns == ["revenue", "quarter"]
    assert np.allclose(df_from_pl["revenue"].to_numpy(), [1000.0, 2500.0, 4200.0])


def test_nulls_propagation_in_arrow_c_data():
    s = kl.Series([1.0, float("nan"), 3.0, 4.0, float("nan")])
    s_masked = kl.nulls.set_null_mask(s, [False, True, False, False, True])
    
    pa_arr = pa.array(s_masked)
    assert pa_arr.null_count == 2
    assert pa_arr[0].as_py() == 1.0
    assert pa_arr[1].as_py() is None
    assert pa_arr[2].as_py() == 3.0
    assert pa_arr[3].as_py() == 4.0
    assert pa_arr[4].as_py() is None

    # Import back and verify null count
    s_imported = kl.Series.from_arrow(pa_arr)
    assert kl.nulls.null_count(s_imported) == 2


def test_capsule_helper_functions():
    df = kl.DataFrame({"x": [10, 20, 30], "y": [1.1, 2.2, 3.3]})
    
    # to_c_stream / from_c_stream
    cap = to_c_stream(df)
    imported = from_c_stream(cap)
    assert imported.shape == (3, 2)
    assert imported.columns == ["x", "y"]
    
    # to_c_array / from_c_array
    s_cap, a_cap = to_c_array(df)
    imported_arr = from_c_array(s_cap, a_cap)
    assert imported_arr.shape == (3, 2)
    assert imported_arr.columns == ["x", "y"]
    
    # to_arrow / from_arrow
    arrow_tbl = to_arrow(df)
    assert isinstance(arrow_tbl, pa.Table)
    df_roundtrip = from_arrow(arrow_tbl)
    assert df_roundtrip.shape == (3, 2)


if __name__ == "__main__":
    test_series_arrow_c_array_numeric()
    test_series_arrow_c_array_strings()
    test_series_arrow_c_array_bool()
    test_dataframe_arrow_c_array_record_batch()
    test_dataframe_arrow_c_stream_table()
    test_polars_interop_via_c_stream()
    test_nulls_propagation_in_arrow_c_data()
    test_capsule_helper_functions()
    print("ALL test_c_data.py TESTS PASSED!")
