import pytest
import openkl as okl


def test_history_advances_data_and_records_failures():
    df = okl.DataFrame({"x": [" A ", "B"]})
    history = df.custom.history()
    history.run("normalize_text", columns="x", case="lower")
    assert history.frame["x"].to_list() == ["a", "b"]
    history.run("validate_rules", rules={"nonempty": lambda f: [True] * len(f)})
    with pytest.raises(KeyError):
        history.run("normalize_text", columns="missing")
    records = history.explain()["records"]
    assert [r["status"] for r in records] == ["success", "success", "failed"]
    assert records[0]["result_summary"]["changes_count"] == 2
    assert records[1]["arguments"]["rules"]["nonempty"]["callable"]
    assert all(r["elapsed_seconds"] >= 0 for r in records)
    assert "workflow_history" in history.report().to_json()
    records.clear()
    assert len(history.explain()["records"]) == 3
    assert df["x"].to_list() == [" A ", "B"]
    with pytest.raises(ValueError):
        history.run("history")
