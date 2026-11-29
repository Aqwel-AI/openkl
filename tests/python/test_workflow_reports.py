import json
import math
import pytest
import openkl as okl
from openkl.analytics.custom.reports import WorkflowReport, dumps, loads


def test_mapping_summary_and_strict_roundtrip(tmp_path):
    result = {"data": okl.DataFrame({"secret": [123]}), "changes": [{"row": 0}],
              "key": (1, None), "value": float("nan"), "passed": True}
    report = WorkflowReport(result, name="clean")
    assert report["data"] is result["data"]
    assert dict(report) == result
    assert report.summary()["changes_count"] == 1
    text = report.to_json(tmp_path / "report.json")
    assert "NaN" not in text and "123" not in text
    assert json.loads(text)["version"] == 1
    restored = WorkflowReport.from_json(text)
    assert restored["key"] == (1, None)
    assert math.isnan(restored["value"])
    assert restored["data"]["$frame"]["rows"] == 1


def test_html_escapes_user_values(tmp_path):
    report = WorkflowReport({"value": "<script>alert(1)</script>"}, name="<evil>")
    text = report.to_html(tmp_path / "report.html")
    assert "<script>" not in text and "&lt;script&gt;" in text
    assert "<evil>" not in text


def test_reserved_keys_and_nonstring_mapping_keys():
    value = {"$float": "not a tag", (1, "a"): {"v": float("inf")}}
    assert loads(dumps(value)) == value
    with pytest.raises(ValueError):
        loads('{"x": 1, "x": 2}')
    with pytest.raises(ValueError):
        WorkflowReport.from_json('{"format":"wrong", "version":1}')
    with pytest.raises(TypeError):
        WorkflowReport({"bad": lambda: None}).to_json()
