"""Actual native gather regression checks; no Python mask-repair helpers."""
import numpy as np
import pytest
import openkl as okl


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64, np.uint8,
                                  np.uint16, np.uint32, np.uint64, np.float16,
                                  np.float32, np.float64, np.bool_])
def test_native_take_fixed_width_validity_and_missing_indices(dtype):
    values = np.array([1, 0, 1], dtype=dtype)
    col = okl.Series(values)._col
    masked = okl._openkl.set_null_mask(col, okl.Series([False, True, False])._col)
    indices = np.array([2, 1, 0, 99, 2**64 - 1], dtype=np.uint64)
    result = okl.Series(okl._openkl.take(masked, indices))
    assert result.dtype == okl.Series(values).dtype
    assert result.is_null().to_list() == [0, 1, 0, 1, 1]
    np.testing.assert_array_equal(result.to_numpy()[[0, 2]], values[[2, 0]])
    filtered = okl.DataFrame({"x": okl.Series(masked)})[okl.Series([False, True, True])]
    assert filtered["x"].is_null().to_list() == [1, 0]


def test_native_string_gather_mask_and_filter():
    s = okl.Series(["a", "b", "c"])
    masked = okl.Series(okl._openkl.set_null_mask(s._col, okl.Series([False, True, False])._col))
    df = okl.DataFrame({"s": masked})
    assert df.take([1, 0])["s"].is_null().to_list() == [1, 0]
    assert df[okl.Series([False, True, True])]["s"].is_null().to_list() == [1, 0]


def test_native_categorical_metadata_survives_mask_and_gather():
    s = okl.Series(["b", "a", "b"], dtype=okl.CategoricalDtype(categories=["a", "b", "unused"], ordered=True))
    masked = okl.Series(okl._openkl.set_null_mask(s._col, okl.Series([False, True, False])._col))
    result = okl.Series(okl._openkl.take(masked._col, np.array([2, 1], dtype=np.uint64)))
    assert result._col.categories == ["a", "b", "unused"]
    assert result._col.is_ordered
    assert result.is_null().to_list() == [0, 1]
    assert result.to_list()[0] == "b"
    empty = okl.DataFrame({"s": masked})[okl.Series([False, False, False])]
    assert empty["s"]._col.categories == ["a", "b", "unused"]


def test_native_vector_gather_validity():
    s = okl.Series([[1, 2], [3, 4]], dtype=okl.Vector(2))
    masked = okl._openkl.set_null_mask(s._col, okl.Series([False, True])._col)
    result = okl.Series(okl._openkl.take(masked, np.array([1, 0, 99], dtype=np.uint64)))
    assert result._col.dimension() == 2
    assert result.is_null().to_list() == [1, 0, 1]
    np.testing.assert_array_equal(result.to_numpy()[1], [1, 2])


def test_native_float16_nan_is_missing_but_infinity_is_not():
    s = okl.Series(np.array([np.nan, np.inf, -np.inf, 1], dtype=np.float16))
    assert s.is_null().to_list() == [1, 0, 0, 0]
    assert s.null_count() == 1
