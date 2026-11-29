import pytest
import numpy as np
import openkl as okl


def test_series_null_detection_float_nan():
    s = okl.Series([10.0, np.nan, 30.0, np.nan, 50.0], name="floats")
    assert s.null_count() == 2

    is_null_mask = s.is_null()
    assert is_null_mask.to_list() == [0, 1, 0, 1, 0]

    is_not_null_mask = s.is_not_null()
    assert is_not_null_mask.to_list() == [1, 0, 1, 0, 1]

    # Aliases
    assert s.isna().to_list() == [0, 1, 0, 1, 0]
    assert s.isnull().to_list() == [0, 1, 0, 1, 0]
    assert s.notna().to_list() == [1, 0, 1, 0, 1]
    assert s.notnull().to_list() == [1, 0, 1, 0, 1]


def test_series_fill_null_scalar_and_strategies():
    s = okl.Series([10.0, np.nan, 30.0, np.nan, 50.0], name="vals")

    # Scalar fill
    filled_0 = s.fill_null(0.0)
    assert filled_0.to_list() == [10.0, 0.0, 30.0, 0.0, 50.0]
    assert filled_0.null_count() == 0

    # Fillna alias
    assert s.fillna(99.0).to_list() == [10.0, 99.0, 30.0, 99.0, 50.0]

    # Forward fill (ffill)
    ffilled = s.fill_null(strategy="forward")
    assert ffilled.to_list() == [10.0, 10.0, 30.0, 30.0, 50.0]

    # Backward fill (bfill)
    bfilled = s.fill_null(strategy="backward")
    assert bfilled.to_list() == [10.0, 30.0, 30.0, 50.0, 50.0]

    # Mean fill: mean of (10, 30, 50) = 30
    mean_filled = s.fill_null(strategy="mean")
    assert mean_filled.to_list() == [10.0, 30.0, 30.0, 30.0, 50.0]

    # Min fill: min is 10
    min_filled = s.fill_null(strategy="min")
    assert min_filled.to_list() == [10.0, 10.0, 30.0, 10.0, 50.0]

    # Max fill: max is 50
    max_filled = s.fill_null(strategy="max")
    assert max_filled.to_list() == [10.0, 50.0, 30.0, 50.0, 50.0]


def test_series_drop_nulls():
    s = okl.Series([1.0, np.nan, 2.0, 3.0, np.nan], name="s")
    dropped = s.drop_nulls()
    assert len(dropped) == 3
    assert dropped.to_list() == [1.0, 2.0, 3.0]
    assert s.dropna().to_list() == [1.0, 2.0, 3.0]


def test_dataframe_null_checks():
    df = okl.DataFrame({
        "a": [1.0, np.nan, 3.0, 4.0],
        "b": [10.0, 20.0, np.nan, 40.0],
        "c": ["x", "y", "z", "w"]
    })

    nc = df.null_count()
    assert nc == {"a": 1, "b": 1, "c": 0}

    is_null_df = df.is_null()
    assert is_null_df["a"].to_list() == [0, 1, 0, 0]
    assert is_null_df["b"].to_list() == [0, 0, 1, 0]
    assert is_null_df["c"].to_list() == [0, 0, 0, 0]


def test_dataframe_fill_and_drop_nulls():
    df = okl.DataFrame({
        "a": [1.0, np.nan, 3.0, 4.0],
        "b": [10.0, 20.0, np.nan, 40.0]
    })

    # Fill scalar
    df_filled = df.fill_null(0.0)
    assert df_filled["a"].to_list() == [1.0, 0.0, 3.0, 4.0]
    assert df_filled["b"].to_list() == [10.0, 20.0, 0.0, 40.0]

    # Fill strategy forward
    df_ffill = df.fill_null(strategy="forward")
    assert df_ffill["a"].to_list() == [1.0, 1.0, 3.0, 4.0]
    assert df_ffill["b"].to_list() == [10.0, 20.0, 20.0, 40.0]

    # Drop nulls across all columns (drops row 1 and row 2)
    df_dropped = df.drop_nulls()
    assert len(df_dropped) == 2
    assert df_dropped["a"].to_list() == [1.0, 4.0]
    assert df_dropped["b"].to_list() == [10.0, 40.0]

    # Drop nulls with subset
    df_subset_a = df.drop_nulls(subset=["a"])
    assert len(df_subset_a) == 3
    assert df_subset_a["a"].to_list() == [1.0, 3.0, 4.0]
