"""DataFrame diagnostics: reference results, boundaries and invalid inputs."""

import builtins
import math

import numpy as np
import pytest

import openkl as okl


def test_sessionize_unsorted_grouped_and_boundary():
    frame = okl.DataFrame({"time": [20, 0, 5, 3, 10, 21],
                           "user": ["a", "a", "a", "b", "a", "b"]})
    before = {name: frame[name].to_list() for name in frame.columns}
    ids = frame.sessionize("time", gap=5, by="user")
    assert ids.to_list() == [2, 0, 0, 1, 0, 3]
    assert ids.name == "session_id"
    assert {name: frame[name].to_list() for name in frame.columns} == before


def test_sessionize_ties_multiple_keys_and_large_integers():
    base = 2**60
    frame = okl.DataFrame({"time": np.array([base + 2, base, base + 1], dtype=np.int64),
                           "a": [1, 1, 1], "b": ["x", "x", "x"]})
    assert frame.sessionize("time", 1, by=["a", "b"]).to_list() == [0, 0, 0]
    ties = okl.DataFrame({"t": [0, 0, 1]})
    assert ties.sessionize("t", 0).to_list() == [0, 0, 1]
    limits = okl.DataFrame({"t": np.array([2**63 - 1, -(2**63)], dtype=np.int64)})
    assert limits.sessionize("t", 1).to_list() == [1, 0]


@pytest.mark.parametrize("gap", [-1, np.nan, np.inf, True, "5"])
def test_sessionize_invalid_gap(gap):
    with pytest.raises(ValueError, match="gap"):
        okl.DataFrame({"t": [0]}).sessionize("t", gap)


def test_sessionize_invalid_times_and_keys():
    with pytest.raises(ValueError, match="times"):
        okl.DataFrame({"t": [0.0, np.nan]}).sessionize("t", 5)
    with pytest.raises(ValueError, match="keys"):
        okl.DataFrame({"t": [0, 1], "key": [1.0, np.inf]}).sessionize("t", 5, by="key")


def test_outlier_reference_and_missing():
    frame = okl.DataFrame({"x": np.array([1, 2, 3, 4, 100, np.nan, np.inf], dtype=np.float64)})
    scores = frame.outlier_scores()["x"].to_numpy()
    # Median=3, median absolute deviation=1, independent hand calculation.
    np.testing.assert_allclose(scores[:5], np.array([2, 1, 0, 1, 97]) * 0.6744897501960817)
    assert np.isnan(scores[5:]).all()


def test_outlier_constant_and_zero_mad():
    scores = okl.DataFrame({"x": [2, 2, 2, 100]}).outlier_scores("x")["x"].to_numpy()
    np.testing.assert_array_equal(scores, [0, 0, 0, np.inf])
    assert np.isnan(okl.DataFrame({"x": [np.nan]}).outlier_scores()["x"].to_numpy()).all()


def test_outlier_extreme_finite_inputs():
    df = okl.DataFrame({"x": np.array([-1e308, 1e308], dtype=np.float64)})
    np.testing.assert_allclose(df.outlier_scores()["x"].to_numpy(), [0.6744897501960817] * 2)


def test_drift_reference_result_and_invalid_rates():
    current = okl.DataFrame({"x": np.array([0, 1, np.nan, np.inf])})
    reference = okl.DataFrame({"x": [1, 2, 3]})
    report = current.drift_report(reference)["x"]
    assert report["ks_distance"] == pytest.approx(2 / 3)
    assert report["current_invalid_rate"] == 0.5
    assert report["current_count"] == 2
    assert report["reference_count"] == 3
    assert reference.drift_report(reference)["x"]["ks_distance"] == 0
    assert okl.DataFrame({"x": [10, 20]}).drift_report(reference)["x"]["ks_distance"] == 1


def test_drift_keeps_large_int_precision_and_mixed_dtypes():
    base = 2**60
    a = okl.DataFrame({"x": np.array([base], dtype=np.int64)})
    b = okl.DataFrame({"x": np.array([base + 1], dtype=np.int64)})
    assert a.drift_report(b)["x"]["ks_distance"] == 1
    b = okl.DataFrame({"x": np.array([float(base)], dtype=np.float64)})
    assert a.drift_report(b)["x"]["ks_distance"] == 0


def test_drift_against_direct_empirical_cdf():
    rng = np.random.default_rng(42)
    for _ in range(10):
        left = rng.integers(-5, 6, size=17).tolist()
        right = rng.integers(-5, 6, size=23).tolist()
        expected = max(abs(sum(v <= x for v in left) / len(left)
                           - sum(v <= x for v in right) / len(right))
                       for x in left + right)
        actual = okl.DataFrame({"x": left}).drift_report(okl.DataFrame({"x": right}))
        assert actual["x"]["ks_distance"] == pytest.approx(expected)


def test_empty_inputs():
    frame = okl.DataFrame({"x": np.array([], dtype=np.float64)})
    assert frame.outlier_scores().shape == (0, 1)
    assert frame.sessionize("x", 5).to_list() == []
    assert math.isnan(frame.drift_report(frame)["x"]["ks_distance"])
    assert math.isnan(frame.drift_report(frame)["x"]["current_invalid_rate"])


def test_explicit_null_bitmap():
    frame = okl.DataFrame({"x": [1.0, 2.0, 3.0]})
    frame["x"] = okl.Series(okl._openkl.set_null_mask(
        frame["x"]._col, okl.Series([False, True, False])._col))
    assert np.isnan(frame.outlier_scores()["x"].to_numpy()[1])
    assert frame.drift_report(frame)["x"]["current_count"] == 2
    with pytest.raises(ValueError, match="times"):
        frame.sessionize("x", 5)
    frame["t"] = [0, 1, 2]
    with pytest.raises(ValueError, match="keys"):
        frame.sessionize("t", 5, by="x")


def test_column_validation():
    frame = okl.DataFrame({"s": ["a", "b"], "n": [1, 2]})
    for operation in (frame.outlier_scores, lambda columns: frame.drift_report(frame, columns)):
        with pytest.raises(TypeError, match="numeric"):
            operation("s")
        with pytest.raises(KeyError):
            operation("missing")
        with pytest.raises(ValueError, match="duplicates"):
            operation(["n", "n"])
    with pytest.raises(TypeError, match="reference"):
        frame.drift_report({})


def test_no_optional_data_library_imports(monkeypatch):
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name.split(".")[0] in {"pandas", "polars", "scipy", "sklearn", "pyarrow"}:
            raise AssertionError(f"Unexpected optional dependency: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    frame = okl.DataFrame({"x": [0, 1, 2]})
    frame.outlier_scores()
    frame.drift_report(frame)
    frame.sessionize("x", 1)
