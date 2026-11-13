import numpy as np
import pytest

import openkl as okl


def test_session_summary():
    df = okl.DataFrame({"session": [1, 0, 1], "t": [10, 1, 5], "value": [2.0, np.nan, 4.0]})
    result = df.custom.session_summary("session", "t", values="value")
    assert result[0] == {"key": (1,), "rows": [0, 2], "event_count": 2, "start": 5,
                         "end": 10, "duration": 5, "aggregates": {"value": {"count": 2, "sum": 6, "mean": 3}}}
    assert result[1]["aggregates"]["value"] == {"count": 0, "sum": 0, "mean": None}


def test_event_gaps_alignment_groups_and_ties():
    df = okl.DataFrame({"t": [10, 0, 5, 5], "g": ["a", "a", "b", "a"]})
    result = df.custom.event_gaps("t", by="g", name="elapsed")
    np.testing.assert_allclose(result.to_numpy(), [5, np.nan, np.nan, 5], equal_nan=True)
    assert result.name == "elapsed"
    base = 2**60
    large = okl.DataFrame({"t": np.array([base + 1, base, base + 1], dtype=np.int64)})
    np.testing.assert_allclose(large.custom.event_gaps("t").to_numpy(), [1, np.nan, 0], equal_nan=True)


def test_funnel_report_order_deadline_and_traces():
    df = okl.DataFrame({"id": ["a", "a", "a", "b", "b", "c"],
                        "event": ["buy", "view", "cart", "view", "buy", "other"],
                        "t": [5, 0, 2, 0, 10, 0]})
    report = df.custom.funnel_report("event", "t", ["view", "cart", "buy"], by="id", max_duration=5)
    assert [s["reached"] for s in report["steps"]] == [2, 1, 1]
    assert report["steps"][0]["conversion_from_previous"] == pytest.approx(2 / 3)
    assert report["steps"][2]["mean_elapsed_from_previous"] == 3
    assert report["entities"][0] == {"key": ("a",), "rows": [1, 2, 0], "completed": True}
    assert report["entities"][1]["rows"] == [3]
    with pytest.raises(ValueError):
        df.custom.funnel_report("event", "t", ["view"], "id")


def test_cohort_retention_no_future_periods_and_no_duplicate_activity():
    df = okl.DataFrame({"id": ["a", "a", "a", "b", "b", "c"], "t": [0, 10, 11, 1, 20, 10]})
    result = df.custom.cohort_retention("id", "t", period=10, max_periods=4)
    assert result == [
        {"cohort": 0, "period": 0, "cohort_size": 2, "active": 2, "retention": 1},
        {"cohort": 0, "period": 1, "cohort_size": 2, "active": 1, "retention":.5},
        {"cohort": 0, "period": 2, "cohort_size": 2, "active": 1, "retention":.5},
        {"cohort": 1, "period": 0, "cohort_size": 1, "active": 1, "retention": 1},
        {"cohort": 1, "period": 1, "cohort_size": 1, "active": 0, "retention": 0}]
    large = okl.DataFrame({"id": [1, 1], "t": np.array([2**60, 2**60 + 1], dtype=np.int64)})
    assert large.custom.cohort_retention("id", "t", period=1)[0]["cohort"] == 2**60
    fractional = okl.DataFrame({"id": [1, 1], "t": np.array([0.0, 1.0], dtype=np.float64)})
    assert fractional.custom.cohort_retention("id", "t", period=.1, max_periods=11)[-1]["active"] == 1
    with pytest.raises(ValueError):
        df.custom.cohort_retention("id", "t", period=0)


def test_interval_join_boundaries_groups_and_limit():
    left = okl.DataFrame({"start": [0, 10, 5], "end": [5, 12, 5], "g": ["a", "a", "a"]})
    right = okl.DataFrame({"s": [5, 2, 10], "e": [8, 3, 11], "g": ["a", "b", "a"]})
    result = left.custom.interval_join(right, right_on=["s", "e"], by="g", how="left")
    assert [(r["left_row"], r["right_row"]) for r in result] == [(0, None), (1, 2), (2, None)]
    both = left.custom.interval_join(right, right_on=["s", "e"], by="g", closed="both")
    assert [(r["left_row"], r["right_row"]) for r in both] == [(0, 0), (1, 2), (2, 0)]
    assert both[0]["overlap_duration"] == 0
    with pytest.raises(ValueError, match="max_pairs"):
        left.custom.interval_join(right, right_on=["s", "e"], closed="both", max_pairs=1)


def test_interval_coverage_union_overlap_and_window():
    df = okl.DataFrame({"s": [0, 2, 3, 8, 8], "e": [5, 4, 6, 9, 8]})
    report = df.custom.interval_coverage("s", "e", window=(-1, 10))[0]
    assert report == {"key": (), "window": (-1, 10), "covered_duration": 7,
                      "overlap_duration": 3, "gaps": [(-1, 0), (6, 8), (9, 10)],
                      "coverage_rate": 7 / 11}
    grouped = okl.DataFrame({"s": [0, 1], "e": [2, 4], "g": ["a", "b"]})
    assert [r["covered_duration"] for r in grouped.custom.interval_coverage("s", "e", by="g")] == [2, 3]


def test_events_empty_invalid_and_missing_inputs():
    empty = okl.DataFrame({"s": np.array([], dtype=np.int64), "e": np.array([], dtype=np.int64),
                           "g": np.array([], dtype=str)})
    assert empty.custom.session_summary("g", "s") == []
    assert empty.custom.event_gaps("s").to_list() == []
    assert empty.custom.cohort_retention("g", "s", 1) == []
    assert empty.custom.funnel_report("g", "s", ["a", "b"], "g")["entity_count"] == 0
    assert empty.custom.interval_join(empty, left_on=["s", "e"]) == []
    assert empty.custom.interval_coverage("s", "e", window=(0, 5))[0]["gaps"] == [(0, 5)]
    with pytest.raises(ValueError):
        okl.DataFrame({"t": [np.nan]}).custom.event_gaps("t")
    with pytest.raises(ValueError):
        okl.DataFrame({"s": [5], "e": [1]}).custom.interval_coverage("s", "e")
    with pytest.raises(ValueError):
        empty.custom.interval_join(empty, left_on=["s", "e"], closed="right")
