import json
import numpy as np
import pytest
import openkl as okl
from openkl.analytics.custom import CleaningPipeline


def test_fit_transform_uses_training_statistics_and_roundtrips(tmp_path):
    train = okl.DataFrame({"g": ["a", "a", "b"], "x": np.array([2., 4., 10.]), "label": ["A", "A", "B"]})
    steps = [{"operation": "normalize_text", "columns": "label", "case": "lower"},
             {"operation": "rare_categories", "columns": "label", "min_count": 2},
             {"operation": "fill_by_group", "columns": "x", "by": "g", "fallback": 0},
             {"operation": "winsorize", "columns": "x", "quantiles": [0, 1]}]
    pipeline = train.custom.pipeline(steps)
    current = okl.DataFrame({"g": ["a", "b", "unseen"], "x": np.array([np.nan, 999., np.nan]), "label": ["A", "C", "B"]})
    before = pipeline.to_json()
    report = pipeline.transform(current)
    assert report["data"]["x"].to_list() == [3, 10, 2]
    assert report["data"]["label"].to_list() == ["a", "__OTHER__", "__OTHER__"]
    assert len(report["steps"]) == 4
    assert pipeline.to_json() == before
    pipeline.save(tmp_path / "cleaning.json")
    restored = CleaningPipeline.load(tmp_path / "cleaning.json")
    assert restored.transform(current)["data"]["x"].to_list() == [3, 10, 2]
    assert restored.explain()["engine"] == "cpu_eager"
    assert train["label"].to_list() == ["A", "A", "B"]


def test_sequential_parse_then_fit_and_schema_errors():
    train = okl.DataFrame({"x": ["0", "10", "20"]})
    pipeline = CleaningPipeline([{"operation": "parse_numeric", "columns": "x"},
                                 {"operation": "winsorize", "columns": "x", "quantiles": [0, 1]}])
    assert not pipeline.explain()["is_fitted"]
    with pytest.raises(RuntimeError):
        pipeline.transform(train)
    assert pipeline.fit_transform(train)["data"]["x"].to_list() == [0, 10, 20]
    assert pipeline.transform(okl.DataFrame({"x": ["999"]}))["data"]["x"].to_list() == [20]
    with pytest.raises(ValueError, match="schema"):
        pipeline.transform(okl.DataFrame({"x": [1]}))
    with pytest.raises(ValueError):
        CleaningPipeline([{"operation": "__import__", "columns": "x"}])


def test_failed_refit_retains_previous_state_and_corruption_rejected():
    df = okl.DataFrame({"x": [1, 2, 3]})
    pipeline = df.custom.pipeline([{"operation": "winsorize", "columns": "x"}])
    before = pipeline.to_json()
    with pytest.raises(KeyError):
        pipeline.fit(okl.DataFrame({"other": [1]}))
    assert before == pipeline.to_json()
    payload = json.loads(before)
    payload["state"]["fitted"][0]["parameters"]["bounds"]["x"][0] = 999
    with pytest.raises(ValueError, match="checksum"):
        CleaningPipeline.from_json(json.dumps(payload))
