"""Regression tests for snapshot audits and incremental workflows."""

from pathlib import Path
import runpy

import numpy as np
import pytest

import openkl as okl


def test_join_limit_precedes_index_expansion(monkeypatch):
    def unexpected_expansion(*args):
        pytest.fail("Join indices were allocated before enforcing max_rows")

    monkeypatch.setattr("openkl.analytics.custom.relationships.join_positions", unexpected_expansion)
    left = okl.DataFrame({"key": [1, 1, 2]})
    right = okl.DataFrame({"key": [1, 1, 3]})
    with pytest.raises(ValueError, match="create 6 rows"):
        left.custom.checked_merge(right, "key", how="outer", validate="many_to_many", max_rows=5)


def test_contract_split_preserves_rows_and_batch_failures():
    frame = okl.DataFrame({"id": [1, 2, 3], "amount": [-5, 10, -2]})
    result = frame.custom.split_contract({"amount": {"min": 0}})
    assert result["data"]["id"].to_list() == [2]
    assert result["rejected"]["id"].to_list() == [1, 3]
    assert result["rejected_positions"].tolist() == [0, 2]
    result = frame.custom.split_contract({"absent": {}})
    assert result["batch_failed"]
    assert len(result["data"]) == 0
    assert len(result["rejected"]) == 3
    contract = {"amount": {"min": 0, "dtype": str(frame["amount"].dtype)}}
    changed = okl.DataFrame({"amount": ["ten"]}).custom.split_contract(contract)
    assert changed["failures"] == [{"column": "amount", "row": None, "rule": "dtype"}]
    assert changed["rejected"]["amount"].to_list() == ["ten"]


def test_snapshot_demo_matches_pandas_and_explains_changed_rows():
    pytest.importorskip("pandas")
    example = Path(__file__).resolve().parents[2] / "examples" / "13_explain_revenue_change.py"
    report, _ = runpy.run_path(str(example))["run_example"]()
    assert {row["group"]: row["delta"] for row in report["groups"]} == {
        ("east",): -80, ("north",): 9}
    assert {row["row_key"]: row["after"][0] for row in report["changed_rows"]} == {
        (2,): "filtered", (3,): "unmatched", (4,): "matched"}


def test_trace_preserves_large_integer_sums_and_equivalent_zero_keys():
    left = okl.DataFrame({"id": [1, 2], "v": np.array([2**60 + 1, 2], dtype=np.int64)})
    right = okl.DataFrame({"id": [1, 2], "g": [0.0, -0.0]})
    trace = left.custom.trace_grouped_sum(right, row_key="id", right_key="id", on="id",
                                          by="g", value="v", predicate=[True, True])
    assert trace["contributors"] == {(0.0,): [(1,), (2,)]}
    assert trace["data"]["v_sum"].to_list() == [2**60 + 3]


def test_historical_join_respects_late_arrivals_and_input_order():
    rows = okl.DataFrame({"id": [1, 1, 2, 1], "as_of": [10, 6, 1, 7]})
    history = okl.DataFrame({"id": [1, 1, 1, 1, 2], "event": [5, 3, 5, 11, 0],
                            "arrived": [8, 4, 7, 4, 2], "x": [50, 30, 51, 110, 20]})
    result = rows.custom.join_historical(history, by="id", cutoff="as_of", event_time="event",
                                         available_at="arrived", feature_columns=["x"])
    assert result["feature_positions"].tolist() == [0, 1, -1, 2]
    assert result["data"]["feature_x"].is_null().to_list() == [0, 0, 1, 0]
    assert result["data"].take([0, 1, 3])["feature_x"].to_list() == [50, 30, 51]


def test_incremental_rollup_matches_pandas_and_only_reads_new_files(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pd = pytest.importorskip("pandas")
    first, second = tmp_path / "first.parquet", tmp_path / "second.parquet"
    pq.write_table(pa.table({"g": ["a", "a"], "v": pa.array([3, None], type=pa.int64())}), first)
    pq.write_table(pa.table({"g": ["a", "b"], "v": [7, 10]}), second)
    rollup = okl.PartitionRollup(by="g", value="v")
    assert rollup.refresh([first])["added_files"] == [str(first.resolve())]
    rollup.save(tmp_path / "checkpoint.json")
    rollup = okl.PartitionRollup.load(tmp_path / "checkpoint.json")
    result = rollup.refresh([first, second])
    assert result["added_files"] == [str(second.resolve())]
    reference = pd.read_parquet([first, second]).groupby("g").v.agg(v_sum="sum", v_count="count")
    pd.testing.assert_frame_equal(pd.DataFrame(result["groups"]).set_index("g"), reference, check_dtype=False)
    assert rollup.refresh([first, second])["added_files"] == []
    pq.write_table(pa.table({"g": ["a"], "v": [9]}), first)
    with pytest.raises(ValueError, match="changed"):
        rollup.refresh([first, second])


def test_named_profile_keeps_wall_time_and_device_events():
    with okl.device("cpu"), okl.profile() as trace:
        with trace.stage("compute"):
            values = okl.array(np.ones(64, dtype=np.float32), device="cpu")
            np.testing.assert_array_equal((values + values).to_numpy(), np.full(64, 2))
    report = trace.workflow_report()
    stage, = report["stages"]
    assert 0 < stage["wall_ns"] <= report["wall_ns"]
    assert any(event["device"].lower() == "cpu" for event in stage["events"])


def test_historical_audit_flags_late_missing_and_expired_values():
    rows = okl.DataFrame({"id": [1, 1, 1, 2], "as_of": [4, 8, 10, 8]})
    history = okl.DataFrame({"id": [1], "event": [2], "arrived": [5], "x": [90], "y": [7]})
    result = rows.custom.join_historical(
        history, by="id", cutoff="as_of", event_time="event", available_at="arrived",
        feature_columns=["x", "y"], max_age={"x": 6})
    assert result["late_candidate_rows"].tolist() == [0]
    assert result["missing_history_rows"].tolist() == [3]
    assert result["feature_audit"]["x"]["expired_rows"] == [2]
    assert result["data"]["feature_x"].is_null().to_list() == [1, 0, 1, 1]
    assert result["data"]["feature_y"].is_null().to_list() == [1, 0, 0, 1]


def test_contract_numeric_bounds_preserve_large_integer_and_fractional_comparisons():
    base = 2**60
    frame = okl.DataFrame({"amount": np.array([base - 1, base, base + 1], dtype=np.int64)})
    checked = frame.custom.validate_contract({"amount": {"min": base, "max": base}})
    assert checked["failures"] == [{"column": "amount", "row": 0, "rule": "min"},
                                    {"column": "amount", "row": 2, "rule": "max"}]
    small = okl.DataFrame({"amount": [-2, -1, 1, 2]})
    checked = small.custom.validate_contract({"amount": {"min": -1.5, "max": 1.5}})
    assert [failure["row"] for failure in checked["failures"]] == [0, 3]
