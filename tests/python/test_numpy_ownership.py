"""NumPy views must retain their native buffers and any borrowed Python owner."""
import gc
import weakref

import numpy as np
import pytest

import openkl as okl


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64])
def test_exported_column_retains_borrowed_numpy_owner(dtype):
    source = np.arange(32, dtype=dtype)
    source_ref = weakref.ref(source)
    series = okl.Series(source, device="cpu")
    view = series.to_numpy()
    del source, series
    gc.collect()
    assert source_ref() is not None
    np.testing.assert_array_equal(view, np.arange(32, dtype=dtype))
    del view
    gc.collect()
    assert source_ref() is None


def test_temporary_arithmetic_and_take_exports_survive_allocator_reuse():
    source = np.arange(257, dtype=np.float64)
    series = okl.Series(source, device="cpu")
    doubled = (series + series).to_numpy()
    selected = series.take([256, 10, 0]).to_numpy()
    del series
    gc.collect()
    churn = [okl.Series(np.full(257, -index, dtype=np.float64), device="cpu") for index in range(32)]
    assert churn
    np.testing.assert_array_equal(doubled, source * 2)
    np.testing.assert_array_equal(selected, source[[256, 10, 0]])


def test_datetime_accessor_export_outlives_temporary_column():
    dates = okl.to_datetime(["2026-01-01T12:00:00Z", "2026-06-15T08:30:45Z"])
    years = dates.dt.year.to_numpy()
    months = dates.dt.month.to_numpy()
    del dates
    gc.collect()
    np.testing.assert_array_equal(years, [2026, 2026])
    np.testing.assert_array_equal(months, [1, 6])


def test_float64_reverse_scalar_subtraction_preserves_precision():
    values = np.array([0.0, 1.0000000001, -3.0000000001], dtype=np.float64)
    result = 0.25 - okl.Series(values, device="cpu")
    assert result.to_numpy().dtype == np.float64
    np.testing.assert_array_equal(result.to_numpy(), 0.25 - values)
