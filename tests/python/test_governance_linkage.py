"""Verification of contract, entity matching, and event inspection workflows."""

import numpy as np
import pytest

import openkl as okl


def test_cross_table_rules_match_keys_and_report_an_exact_sum_difference():
    items = okl.DataFrame({"invoice": [1, 1, 2], "charge": np.array([2**60, 1, 5], dtype=np.int64)})
    invoices = okl.DataFrame({"id": [1, 3], "balance": np.array([2**60, 9], dtype=np.int64)})
    report = items.custom.validate_relationships({"invoices": invoices}, {
        "known_invoice": {"kind": "foreign_key", "table": "invoices", "by": "invoice", "right_by": "id"},
        "balanced": {"kind": "grouped_sum", "table": "invoices", "by": "invoice", "right_by": "id",
                     "value": "charge", "right_value": "balance"},
    })
    assert not report["passed"]
    failures = report["rules"]["balanced"]["failures"]
    assert failures[0] == {"key": (1,), "actual": 2**60 + 1, "expected": 2**60}
    assert failures[1]["expected"] is None
    assert report["rules"]["known_invoice"]["failures"][0]["row"] == 2


def test_validation_budget_counts_affected_rows_not_rule_hits():
    frame = okl.DataFrame({"a": [-1, 1, 3, 4], "b": [-2, 100, 7, 4]})
    contract = {"a": {"min": 0}, "b": {"min": 0, "max": 10}}
    rules = {"min": {"action": "quarantine", "max_fraction": 0.2}, "max": {"action": "warn"}}
    report = frame.custom.apply_validation_budgets(contract, rules)
    assert report["passed"]
    assert [row["rows"] for row in report["decisions"]] == [1, 1]
    assert report["rejected"]["a"].to_list() == [-1]
    assert report["data"]["b"].to_list() == [100, 7, 4]
    fail = frame.custom.apply_validation_budgets(contract, {"min": {"action": "warn"}})
    assert not fail["passed"] and len(fail["data"]) == 0


def test_segment_anomalies_use_reference_and_keep_small_groups_separate():
    baseline = okl.DataFrame({"region": ["a", "a", "a", "b", "b", "b"], "v": [10, 10, 10, 9, 10, 11]})
    after = okl.DataFrame({"region": ["a", "a", "b", "c"], "v": [15, 10, 25, 1]})
    report = after.custom.segment_anomalies("v", by="region", reference=baseline)
    assert [(item["row"], item["reason"]) for item in report["anomalies"]] == [(0, "zero_spread"), (2, "threshold")]
    assert report["insufficient_reference_rows"] == [3]


def test_unit_normalization_preserves_original_and_rejects_wrong_dimension():
    frame = okl.DataFrame({"measure": np.array([10.0, 32.0, 273.15, 100.0], dtype=np.float64),
                          "unit": ["kg", "F", "K", "C"]})
    report = frame.custom.normalize_units("measure", "unit", target="C")
    result = report["data"]
    assert result["measure"].to_list() == frame["measure"].to_list()
    assert report["failures"][0]["row"] == 0
    assert result["measure_normalized"].is_null().to_list() == [1, 0, 0, 0]
    assert result.take([1, 2, 3])["measure_normalized"].to_list() == pytest.approx([0, 0, 100])


def test_audit_local_times_distinguishes_fold_gap_and_normal_time():
    frame = okl.DataFrame({"local": ["2024-11-03T01:30", "2024-03-10T02:30", "2024-03-10T03:30", "bad"]})
    result = frame.custom.audit_local_times("local", zone="America/New_York")
    assert [item["status"] for item in result["rows"]] == ["ambiguous", "nonexistent", "unique", "invalid"]
    assert result["rows"][0]["utc_candidates"] == ["2024-11-03T05:30:00+00:00", "2024-11-03T06:30:00+00:00"]
    assert result["rows"][1]["utc_candidates"] == []


def test_category_repairs_leave_ambiguous_labels_unresolved():
    frame = okl.DataFrame({"city": [" New York ", "LA", " lOnDon ", "none"]})
    report = frame.custom.suggest_category_repairs("city", ["New York", "Los Angeles", "London", "LONDON"],
                                                   aliases={"LA": "Los Angeles"})
    assert [(row["row"], row["suggested"]) for row in report["suggestions"]] == [(0, "New York"), (1, "Los Angeles")]
    assert report["unresolved"][0]["candidates"] == ["LONDON", "London"]
    assert frame["city"].to_list()[1] == "LA"


def test_range_join_attaches_left_closed_payload_and_rejects_overlaps():
    left = okl.DataFrame({"point": [-1, 0, 10, 15, 20], "market": ["US"] * 5})
    right = okl.DataFrame({"start": [10, 0], "stop": [20, 10], "location": ["US", "US"], "tier": ["b", "a"]})
    report = left.custom.range_join(right, on="point", lower="start", upper="stop", by="market",
                                    right_by="location", right_columns=["tier"])
    assert report["right_positions"].tolist() == [-1, 1, 0, 0, -1]
    assert report["data"]["range_tier"].is_null().to_list() == [1, 0, 0, 0, 1]
    right["stop"] = [20, 11]
    with pytest.raises(ValueError, match="Overlapping"):
        left.custom.range_join(right, on="point", lower="start", upper="stop")


def test_nearest_geo_join_crosses_antimeridian_and_has_range_and_work_limits():
    left = okl.DataFrame({"lat": [0.0, 70.0, 100.0], "lon": [179.9, 0.0, 0.0]})
    right = okl.DataFrame({"lat": [0.0, 0.0], "lon": [170.0, -179.9], "site": ["a", "b"]})
    report = left.custom.nearest_geo_join(right, max_distance_km=50, right_columns="site")
    assert report["right_positions"].tolist() == [1, -1, -1]
    assert report["distance_km"][0] == pytest.approx(22.239, rel=0.001)
    assert report["invalid_left_rows"].tolist() == [2]
    with pytest.raises(ValueError, match="exceed max_pairs"):
        left.custom.nearest_geo_join(right, max_pairs=3)


def test_duplicate_clusters_respect_blocks_and_return_evidence():
    frame = okl.DataFrame({"id": [4, 2, 3, 1], "name": ["ACME Ltd", "ACME Limited", "Acme Ltd", "Other"],
                          "market": ["US", "US", "GB", "US"]})
    opts = {"row_key": "id", "name": "name", "block_by": "market", "aliases": {"ltd": "limited"}}
    report = frame.custom.cluster_duplicate_entities(**opts)
    assert report["clusters"] == [[(4,), (2,)]]
    assert report["evidence"] == [{"left_key": (4,), "right_key": (2,), "score": 1.0}]
    with pytest.raises(ValueError, match="exceed max_pairs"):
        frame.custom.cluster_duplicate_entities(max_pairs=2, **opts)


def test_canonical_entity_has_field_level_provenance_and_recency():
    frame = okl.DataFrame({"id": [1, 1, 1], "source": ["crm", "web", "web"], "updated": [5, 1, 9],
                          "name": ["Correct", "Web A", "Web B"], "phone": ["111", "222", "333"]})
    report = frame.custom.canonical_entities(by="id", source="source", updated_at="updated",
                                             preferences={"name": ["crm"], "phone": ["web"]})
    assert report["data"]["name"].to_list() == ["Correct"]
    assert report["data"]["phone"].to_list() == ["333"]
    assert report["source_positions"] == {"name": [0], "phone": [2]}


def test_relationship_graph_reports_observed_cardinality_and_orphans():
    transactions = okl.DataFrame({"customer": [1, 1, 2]})
    customers = okl.DataFrame({"id": [1, 3]})
    report = okl.relationship_graph({"orders": transactions, "customers": customers}, [
        {"left": "orders", "right": "customers", "by": "customer", "right_by": "id"},
    ])
    edge, = report["edges"]
    assert (edge["cardinality"], edge["unmatched_left_rows"], edge["unmatched_right_rows"]) == ("many_to_one", 1, 1)
    assert "T0 -->" in report["mermaid"]


def test_hierarchy_identifies_offsetting_changes_at_lower_level():
    baseline = okl.DataFrame({"country": ["US", "US"], "region": ["a", "b"], "value": [4, 6]})
    current = okl.DataFrame({"country": ["US", "US"], "region": ["a", "b"], "value": [5, 5]})
    report = current.custom.reconcile_hierarchy(baseline, levels=["country", "region"], value="value")
    assert not report["passed"]
    assert [(row["level"], row["delta"]) for row in report["groups"]] == [(1, 0), (2, 1), (2, -1)]


def test_session_inspection_shows_which_boundary_changes():
    frame = okl.DataFrame({"time": [8, 0, 4, 20], "user": ["a"] * 4})
    result = frame.custom.inspect_sessions("time", 3, by="user", alternative_gap=4)
    assert (result["sessions"], result["alternative_sessions"]) == (4, 2)
    assert result["changed_boundary_rows"] == [0, 2]
    assert result["events"][0]["previous_row"] == 2
    assert result["events"][3]["reason"] == "gap_exceeded"


def test_time_in_state_collapses_repeated_states_and_keeps_open_interval():
    frame = okl.DataFrame({"time": [8, 0, 4, 17], "state": ["queued", "queued", "queued", "done"]})
    report = frame.custom.time_in_state("state", "time")
    assert [(row["state"], row["duration"], row["open"]) for row in report["intervals"]] == [
        ("queued", 17, False), ("done", None, True)]
    bounded = frame.custom.time_in_state("state", "time", observed_until=20)
    assert bounded["totals"][1]["duration"] == 3
