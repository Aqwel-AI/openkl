import numpy as np
import pytest
import importlib
import openkl as okl
jit = importlib.import_module("openkl.compute.jit")


def test_row_expression_runs_without_metal_or_numba(monkeypatch):
    monkeypatch.setattr(jit._openkl, "is_metal_available", lambda: False)
    monkeypatch.setattr(jit, "HAS_NUMBA", False)
    df = okl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]}, device="cpu")
    np.testing.assert_array_equal(df.apply("c0 * 2.0f + c1", columns=["a", "b"]).to_numpy(), [6, 9, 12])
    np.testing.assert_array_equal(df.apply("a + b", engine="cpu").to_numpy(), [5, 7, 9])
    np.testing.assert_array_equal(df.apply("2.0f", engine="cpu").to_numpy(), [2, 2, 2])


def test_nullable_used_columns_and_math_expressions(monkeypatch):
    monkeypatch.setattr(jit._openkl, "is_metal_available", lambda: False)
    source = okl.Series([4., 9.], device="cpu")
    np.testing.assert_allclose(jit.apply_series_udf(source, "sqrt(x) + 1", engine="auto").to_numpy(), [3, 4])
    df = okl.DataFrame({"a": [1., 2.], "unused": [np.nan, np.nan]}, device="cpu")
    assert df.apply("c0 + 1", engine="cpu").is_null().to_list() == [0, 0]
    assert df.apply("c0 + c1", engine="cpu").is_null().to_list() == [1, 1]


def test_row_callable_supports_column_names_and_positions_without_numba(monkeypatch):
    monkeypatch.setattr(jit, "HAS_NUMBA", False)
    frame = okl.DataFrame({"a": [1, 2], "b": [4, 5]}, device="cpu")
    result = frame.apply(lambda row: row["a"] + row[0], columns=["b", "a"], engine="numba")
    np.testing.assert_array_equal(result.to_numpy(), [5, 7])


@pytest.mark.parametrize("expression", ["__import__('os').system('true')", "x.__class__", "sqrt(x, x)", "missing + x"])
def test_cpu_expression_rejects_code_and_mutating_ufunc_arguments(expression):
    source = okl.Series([4., 9.], device="cpu")
    with pytest.raises(ValueError):
        jit.apply_series_udf(source, expression, engine="cpu")
    assert source.to_list() == [4, 9]
