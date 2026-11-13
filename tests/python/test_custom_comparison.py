import numpy as np
import pytest

import openkl as okl


def test_categorical_drift():
    a = okl.DataFrame({"s": ["a", "a", "c", "c"]})
    b = okl.DataFrame({"s": ["a", "b"]})
    report = a.custom.categorical_drift(b, "s")["s"]
    assert report["total_variation"] ==.5
    assert report["new_categories"] == ["c"]
    assert report["disappeared_categories"] == ["b"]
    assert [r["value"] for r in report["categories"]] == ["a", "b", "c"]


def test_missingness_drift():
    a = okl.DataFrame({"x": [1.0, np.nan, np.inf, np.nan]})
    b = okl.DataFrame({"x": [1.0, 2.0]})
    assert a.custom.missingness_drift(b)["x"] == {"current_missing": 2, "reference_missing": 0,
                                               "current_rate":.5, "reference_rate": 0, "delta":.5}


def test_schema_diff():
    a = okl.DataFrame({"x": [1.0], "z": [1], "new": [2]})
    b = okl.DataFrame({"z": [1], "x": [1], "old": [3]})
    assert a.custom.schema_diff(b) == {"added": ["new"], "removed": ["old"], "changed": [
        {"column": "x", "current": "DataType.Float32", "reference": "DataType.Int32"}], "column_order_changed": True}


def test_compare_rows_insert_delete_change_and_tolerance():
    a = okl.DataFrame({"id": [2, 3, 1], "x": np.array([20.01, 30, 1], dtype=np.float64)})
    b = okl.DataFrame({"id": [1, 2, 4], "x": [1, 20, 40]})
    report = a.custom.compare_rows(b, keys="id")
    assert report["inserted"] == [{"key": (3,), "row": 1}]
    assert report["deleted"] == [{"key": (4,), "row": 2}]
    assert report["changed"] == [{"key": (2,), "current_row": 0, "reference_row": 1,
                                  "column": "x", "before": 20, "after": 20.01}]
    assert report["unchanged_count"] == 1
    assert a.custom.compare_rows(b, "id", atol=.02)["changed"] == []
    duplicate = okl.DataFrame({"id": [1, 1], "x": [1, 2]})
    with pytest.raises(ValueError, match="unique"):
        a.custom.compare_rows(duplicate, "id")


def test_compare_rows_preserves_exact_integer_comparison():
    a = okl.DataFrame({"id": [1], "x": np.array([2**60 + 1], dtype=np.int64)})
    b = okl.DataFrame({"id": [1], "x": np.array([2**60], dtype=np.int64)})
    assert len(a.custom.compare_rows(b, "id")["changed"]) == 1


def test_reconcile_totals_missing_groups_invalids_and_tolerances():
    a = okl.DataFrame({"g": ["a", "a", "b", "c"], "x": [1.0, 2.0, np.nan, 5.0]})
    b = okl.DataFrame({"g": ["a", "b", "d"], "x": [3.1, 0.0, 1.0]})
    report = a.custom.reconcile_totals(b, "g", "x", atol=.2)
    assert [r["matched"] for r in report] == [True, True, False, False]
    assert report[1]["current_valid_count"] == 0
    assert report[2]["current_total"] is None
    assert report[3]["reference_total"] is None
    large = okl.DataFrame({"g": [1, 1], "x": np.array([2**62, 2**62], dtype=np.int64)})
    assert large.custom.reconcile_totals(large, "g", "x")[0]["current_total"] == 2**63


def test_change_points_cusum_reference_and_arguments():
    df = okl.DataFrame({"x": [0.0, 0.0, 0.0, 5.0, 5.0, 5.0]})
    assert df.custom.change_points("x", threshold=4, min_segment=3) == [
        {"row": 3, "direction": "up", "score": 5, "baseline": 0}]
    assert df.custom.change_points("x", threshold=100) == []
    assert df.custom.change_points("x", threshold=4, drift=5) == []
    with pytest.raises(ValueError):
        df.custom.change_points("x", threshold=0)
    with pytest.raises(ValueError):
        df.custom.change_points("x", threshold=4, min_segment=0)


def test_comparison_empty_missing_and_invalid():
    df = okl.DataFrame({"x": np.array([], dtype=np.float64)})
    assert df.custom.categorical_drift(df, "x")["x"]["total_variation"] is None
    assert df.custom.missingness_drift(df)["x"]["delta"] is None
    assert df.custom.compare_rows(df, "x")["unchanged_count"] == 0
    pair = okl.DataFrame({"g": np.array([], dtype=np.int64), "x": np.array([], dtype=np.float64)})
    assert pair.custom.reconcile_totals(pair, "g", "x") == []
    assert df.custom.change_points("x", 1) == []
    with pytest.raises(KeyError):
        df.custom.categorical_drift(df, "missing")
    with pytest.raises(ValueError):
        df.custom.compare_rows(df, "x", atol=-1)
    with pytest.raises(TypeError):
        df.custom.schema_diff({})
