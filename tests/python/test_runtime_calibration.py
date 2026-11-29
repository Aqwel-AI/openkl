"""Observable cache publication, real device calibration, and trace exports."""
import concurrent.futures
import json
import math

import numpy as np
import pytest

import openkl as okl
from openkl.calibration import _store_report


def test_concurrent_cache_writers_publish_complete_reports(tmp_path):
    path = tmp_path / "shared" / "calibration.json"

    def publish(index):
        _store_report(path, {"writer": index, "samples": [index] * 1000})

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(publish, range(32)))
    result = json.loads(path.read_text())
    assert result["samples"] == [result["writer"]] * 1000
    assert not list(path.parent.glob("*.tmp"))


@pytest.mark.parametrize("device", ["metal", "cuda", "hip"])
def test_real_calibration_cache_and_context_restoration(device, tmp_path):
    if not getattr(okl, "is_" + device + "_available")():
        pytest.skip(device + " device unavailable")
    previous_model = okl.get_dispatch_cost_model(device)
    path = tmp_path / "calibration.json"
    path.write_text("[]")  # Valid JSON of the wrong shape is not a valid cache.
    try:
        with okl.device("auto"):
            result = okl.calibrate_devices(device, cache_path=path, repeats=3)
            assert okl.get_device() == "auto"
            assert not result["cache_hit"]
            assert all(math.isfinite(v) and v >= 0 for v in result["rates"].values())
            cached = okl.calibrate_devices(device, cache_path=path, repeats=3)
            assert cached["cache_hit"] and cached["rates"] == result["rates"]
            assert okl.get_dispatch_cost_model(device) == result["rates"]
            contents = json.loads(path.read_text())
            contents["identity"]["hardware_runtime"] = "different runtime"
            path.write_text(json.dumps(contents))
            refreshed = okl.calibrate_devices(device, cache_path=path, repeats=3)
            assert not refreshed["cache_hit"]
            assert refreshed["identity"]["hardware_runtime"] != "different runtime"
            assert okl.get_device() == "auto"
    finally:
        okl.set_dispatch_cost_model(device, previous_model)


def test_invalid_model_does_not_replace_installed_policy():
    device = "metal"
    previous = okl.get_dispatch_cost_model(device)
    with pytest.raises(ValueError):
        okl.set_dispatch_cost_model(device, {"cpu_gflops": float("nan")})
    assert okl.get_dispatch_cost_model(device) == previous
    with pytest.raises(ValueError, match="Unknown dispatch rate"):
        okl.set_dispatch_cost_model(device, {"misspelled_rate": 100})


def test_profile_export_preserves_dtype_and_unknown_device_timing(tmp_path):
    values = okl.array(np.ones(16, dtype=np.float32), dtype="float32", device="cpu")
    with okl.device("cpu"), okl.profile() as session:
        result = values + values
    np.testing.assert_array_equal(result.to_numpy(), np.full(16, 2, dtype=np.float32))
    path = tmp_path / "trace.json"
    report = json.loads(session.export_json(path))
    assert json.loads(path.read_text()) == report
    assert report["schema"] == 1 and report["dropped_events"] == 0
    adds = [event for event in report["events"] if event["op_name"] == "add"]
    assert adds and adds[0]["dtype"] == "float32"
    assert adds[0]["device"] == "CPU" and adds[0]["device_duration_ns"] is None
