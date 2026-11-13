import numpy as np
import pytest
import openkl as okl
from openkl.analytics.custom import BaselineMonitor


def test_numeric_categorical_monitor_thresholds_and_roundtrip(tmp_path):
    reference = okl.DataFrame({"x": np.array([0., 1., 2., 3.]), "s": ["a", "a", "b", "b"]})
    monitor = reference.custom.fit_monitor(bins=2)
    assert monitor.compare(reference)["metrics"]["x"]["drift"] == 0
    current = okl.DataFrame({"x": np.array([10., 11., 12., np.nan]), "s": ["c", "c", "c", "c"]})
    report = monitor.compare(current, {"x": {"drift":.1, "missing_rate_increase":.1}, "s": {"drift":.2}})
    assert not report["passed"]
    assert {(f["column"], f["rule"]) for f in report["failures"]} == {("x", "drift"), ("x", "missing_rate_increase"), ("s", "drift")}
    assert report["metrics"]["s"]["drift"] == 1
    monitor.save(tmp_path / "baseline.json")
    loaded = BaselineMonitor.load(tmp_path / "baseline.json")
    assert loaded.compare(current)["metrics"] == monitor.compare(current)["metrics"]


def test_constant_large_integer_baseline_and_schema_failures():
    value = 2**60
    reference = okl.DataFrame({"x": np.array([value, value], dtype=np.int64)})
    current = okl.DataFrame({"x": np.array([value + 1], dtype=np.int64)})
    monitor = reference.custom.fit_monitor()
    assert monitor.compare(current)["metrics"]["x"]["drift"] == 1
    assert not monitor.compare(okl.DataFrame({"other": [1]}))["passed"]
    assert monitor.compare(okl.DataFrame({"x": [1.0]}))["failures"][0]["rule"] == "dtype_changed"
    with pytest.raises(ValueError):
        monitor.compare(current, {"x": {"unknown":.1}})


def test_empty_baseline_requested_metric_fails_explicitly():
    empty = okl.DataFrame({"x": np.array([], dtype=np.float64)})
    monitor = empty.custom.fit_monitor()
    assert monitor.compare(empty)["passed"]
    report = monitor.compare(empty, {"x": {"drift":.1}})
    assert report["failures"][0]["reason"] == "insufficient_data"
