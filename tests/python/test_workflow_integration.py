import builtins
from pathlib import Path
import runpy
import numpy as np
import pytest
import openkl as okl


def test_all_capabilities_without_optional_imports(tmp_path, monkeypatch):
    real_import = builtins.__import__
    def guarded(name, *args, **kwargs):
        if name.split(".")[0] in {"pandas", "polars", "scipy", "sklearn", "pyarrow"}:
            raise AssertionError(f"Unexpected optional data dependency: {name}")
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", guarded)
    path = Path(__file__).resolve().parents[2] / "examples" / "12_reusable_audited_workflows.py"
    result = runpy.run_path(str(path))["run_examples"](tmp_path)
    assert result["unique"]["passed"] and result["foreign"]["passed"]
    assert result["required"]["passed"]
    assert result["joined"]["data"]["region"].to_list() == ["north", "south"]
    assert not result["monitoring"]["passed"]
    assert result["disk_validation"]["failure_count"] == 2
    assert result["inspection"]["engine"] == "cpu_eager"
    assert (tmp_path / "cleaning_report.html").exists


def test_joins_preserve_large_integer_keys_and_empty_results():
    value = 2**60
    a = okl.DataFrame({"id": np.array([value], dtype=np.int64), "v": [1]})
    b = okl.DataFrame({"id": np.array([value + 1], dtype=np.int64), "v": [2]})
    joined = a.custom.checked_merge(b, "id", how="outer", validate="one_to_one")["data"]
    assert joined["id"].to_list() == [value, value + 1]
    assert a.custom.checked_merge(b, "id")["data"].shape == (0, 3)
    with pytest.raises(ValueError):
        a.custom.checked_merge(b, "id", how="outer", max_rows=1)


def test_report_rejects_nonstandard_wire_constants():
    from openkl.analytics.custom import WorkflowReport
    with pytest.raises(ValueError):
        WorkflowReport.from_json('{"format":"openkl.workflow_report","version":1,"name":"x","result":{"bad":NaN}}')
