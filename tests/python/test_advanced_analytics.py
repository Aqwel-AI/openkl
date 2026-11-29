"""Verification for assignment and elapsed-time analytical workflows."""

from itertools import permutations

import numpy as np
import pytest

import openkl as okl
from openkl.analytics.custom._utils import series
from openkl.analytics.custom.matching import MatchReview, _maximum_weight_assignment


def test_metric_definition_reused_across_frames_and_grouped():
    definition = okl.DataFrame({"x": [0]}).custom.define_metric(
        "conversion", value="converted", aggregation="rate", by="region")
    frame = okl.DataFrame({"region": ["east", "east", "west"], "converted": [1, 0, 1]})
    result = frame.custom.evaluate_metric(definition)
    assert result["metric"] == "conversion"
    assert {row["group"]: row["value"] for row in result["groups"]} == {
        ("east",): .5, ("west",): 1.0}
    assert okl.DataFrame({"n": [1, 2]}).custom.evaluate_metric(
        okl.DataFrame({"n": []}).custom.define_metric("rows", aggregation="count"))["groups"][0]["value"] == 2


def test_contribution_chart_has_waterfall_effects_and_linked_group_evidence():
    before = okl.DataFrame({"segment": ["a", "a", "b", "b"], "value": [0, 0, 2, 2]})
    after = okl.DataFrame({"segment": ["a", "a", "b", "b"], "value": [1, 1, 2, 2]})
    chart = after.custom.contribution_chart(before, by="segment", value="value")
    assert chart["delta"] == pytest.approx(.5)
    assert [effect["label"] for effect in chart["effects"][:2]] == [
        "Within-group change", "Population mix change"]
    assert 'href="#evidence-group-0"' in chart["html"]
    assert 'id="evidence-group-0"' in chart["html"]


def test_ml_feature_recipe_fit_transform_and_dependency_tracking():
    train = okl.DataFrame({"age": series([10, None, 30], "age"), "city": ["A", "B", "A"]})
    recipe = train.custom.fit_features(["age", "city"], categorical=["city"])
    transformed = okl.DataFrame({"age": series([None, 20], "age"), "city": ["C", "A"]}).custom.transform_features(recipe)
    assert transformed["matrix"].shape == (2, 3)
    assert transformed["matrix"][0].tolist() == [20.0, 0.0, 0.0]
    assert train.custom.feature_dependencies(recipe)["features"][-1]["sources"] == ["city"]


def test_ml_parity_target_encoding_slices_and_batch_inference():
    train = okl.DataFrame({"id": [1, 2, 3, 4], "cat": ["a", "a", "b", "b"],
                           "x": [1., 2., 3., 4.], "y": [0, 1, 1, 1], "pred": [0, 1, 0, 1]})
    parity = train.custom.compare_feature_parity(train, by="id", features=["x"])
    assert parity["features"][0]["mismatch_count"] == 0
    encoded = train.custom.target_encode_oof("cat", "y", folds=2, entity="id")
    assert len(encoded["encoded"]) == 4 and len(set(encoded["folds"])) == 2
    scores = train.custom.evaluate_slices("pred", "y", by="cat")
    assert all(row["count"] == 2 for row in scores["slices"])
    batches = list(train.custom.batch_inference(lambda x: x[:, 0] * 2, features=["x"], row_id="id", batch_size=3))
    assert batches[0]["row_ids"] == [1, 2, 3] and batches[1]["predictions"].tolist() == [8.]


def test_ml_dataset_comparison_and_split_diagnostics():
    frame = okl.DataFrame({"t": list(range(10)), "label": [0, 1] * 5, "fold": [0] * 5 + [1] * 5})
    split = frame.custom.rolling_time_splits("t", first_test=5, count=1, test_window=5, step=5)
    diag = frame.custom.explain_splits(split, on="t", label="label")
    assert diag["splits"][0]["overlap"] == 0
    compared = frame.custom.compare_ml_datasets(frame, label="label", split="fold", features=["t"])
    assert compared["schema_equal"] and compared["split_overlap"] == 2


def test_join_order_uses_key_cardinality_and_reports_estimates():
    a = okl.DataFrame({"id": [1, 2, 3, 4]})
    b = okl.DataFrame({"id": [1, 1, 2, 2, 3, 3, 4, 4]})
    c = okl.DataFrame({"id": [1, 2]})
    plan = a.custom.suggest_join_order([a, b, c], [(0, 1, "id", "id"), (1, 2, "id", "id")])
    assert plan["order"][0] == 2
    assert all(step["estimated_rows"] > 0 for step in plan["steps"])


def test_late_event_correction_recounts_only_touched_windows():
    old = okl.DataFrame({"time": [1, 11]})
    late = okl.DataFrame({"time": [2, 3]})
    report = old.custom.correct_late_events(late, on="time", window=10)
    assert report["updated_windows"] == [{"window_start": 0, "group": (), "event_count": 3}]


def test_event_sequence_match_and_seasonal_monitoring():
    events = okl.DataFrame({"user": [1] * 4, "time": [1, 2, 4, 10],
                            "kind": ["signup", "view", "payment", "refund"]})
    matches = events.custom.match_event_sequences("kind", "time", ["signup", "payment"], by="user", within=5)
    assert matches["matches"][0]["duration"] == 3
    seasonal = okl.DataFrame({"time": [0, 1, 10, 11, 20, 21], "value": [1., 1., 1., 1., 4., 1.]})
    report = seasonal.custom.seasonal_baseline("time", "value", season_length=10,
                                                current_period=2, baseline_periods=2, threshold=2)
    assert report["slots"][0]["alert"]


def test_backfill_plan_propagates_dependencies_and_partitions():
    frame = okl.DataFrame({"x": [1]})
    plan = frame.custom.plan_backfill(["raw"], {"clean": ["raw"], "features": ["clean"], "report": ["features"]},
                                     partitions={"raw": ["2025-01", "2025-02"]})
    assert [item["dataset"] for item in plan["rebuild"]] == ["clean", "features", "report"]
    assert plan["rebuild"][-1]["partitions"] == ["2025-01", "2025-02"]


def test_top_k_and_report_field_exports():
    frame = okl.DataFrame({"x": [9, 1, 8, 2, 7]})
    assert frame.custom.top_k("x", 2)["x"].to_list() == [9, 8]
    report = frame.custom.report({"safe": 1, "private": 2})
    assert '"private"' not in report.to_json(fields=["safe"])
    assert "&quot;safe&quot;" in report.to_html(fields=["safe"])


def test_arrow_batch_exchange_roundtrips_small_batches():
    pa = pytest.importorskip("pyarrow")
    from openkl.storage import from_arrow_batches, to_arrow_batches
    frame = okl.DataFrame({"x": list(range(5))})
    batches = list(to_arrow_batches(frame, batch_size=2))
    assert [batch.num_rows for batch in batches] == [2, 2, 1]
    restored = [part["x"].to_list() for part in from_arrow_batches(batches)]
    assert restored == [[0, 1], [2, 3], [4]]


def test_interop_diagnostics_and_io_guidance():
    frame = okl.DataFrame({"value": [1, 2]})
    caps = frame.custom.capability_report()
    assert caps["capabilities"]["custom_scalar_analytics"]["available"]
    report = frame.custom.explain_io_error("read_csv", ValueError("invalid column amount"),
                                           path="data.csv", examples=["oops"], setting="schema")
    assert report["column"] == "amount" and report["examples"] == ["oops"]


def test_optional_interchange_roundtrips_when_dependencies_exist():
    frame = okl.DataFrame({"value": [1, 2, 3]})
    if __import__("importlib").util.find_spec("polars"):
        assert frame.custom.check_polars_roundtrip()["passed"]
    if __import__("importlib").util.find_spec("duckdb"):
        import duckdb
        connection = duckdb.connect()
        result = frame.custom.query_duckdb(connection, "select sum(value) as total from openkl_input")
        assert result["total"].to_list() == [6]
        connection.close()


def test_data_change_review_surfaces_schema_contract_and_metrics():
    before = okl.DataFrame({"id": [1, 2], "amount": [2., 3.]})
    after = okl.DataFrame({"id": [1, 2], "amount": [2., 4.], "extra": [0, 0]})
    definition = before.custom.define_metric("revenue", value="amount", aggregation="sum")
    review = after.custom.review_data_change(before, contract={"amount": {"min": 0}}, metrics=[definition])
    assert any(row["column"] == "extra" for row in review["schema_changes"])
    assert review["contract"]["passed"]


def test_workflow_ops_checkpoint_publication_rules_health_and_progress(tmp_path):
    from openkl.storage import (DatasetArtifactManifest, DatasetHealthHistory, ResumableBatchJob, domain_rule_pack,
                                process_batches, publish_atomic_directory)
    checkpoint = ResumableBatchJob(tmp_path / "checkpoint.json")
    batches = [("a", "sig-a", 2), ("b", "sig-b", 3)]
    progress = []
    assert list(process_batches(batches, lambda x: x * 2, progress=progress.append,
                               checkpoint=checkpoint)) == [("a", 4), ("b", 6)]
    assert checkpoint.pending(batches) == [] and len(progress) == 2
    assert "order_id" in domain_rule_pack("orders")
    target = publish_atomic_directory(tmp_path / "published", lambda stage: (stage / "data.txt").write_text("ok"),
                                      validate=lambda stage: (stage / "data.txt").exists())
    assert (target / "data.txt").read_text() == "ok"
    history = DatasetHealthHistory(tmp_path / "health.jsonl")
    history.append("orders", {"passed": True}, recorded_at="now")
    assert history.read("orders")[0]["summary"] == {"passed": True}
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text("x,y\n1,a\n2,b\n3,c\n", encoding="utf-8")
    from openkl.analytics.lazy import scan_csv
    streamed = list(scan_csv(csv_path).select("x").collect_batches(batch_size=2))
    assert [value for part in streamed for value in part["x"].to_list()] == [1, 2, 3]
    artifact = tmp_path / "data.txt"
    artifact.write_text("stable")
    manifest = DatasetArtifactManifest.capture([artifact], version="v1", recipe="recipe-hash")
    saved_manifest = tmp_path / "manifest.json"
    manifest.save(saved_manifest)
    loaded_manifest = DatasetArtifactManifest.load(saved_manifest)
    assert loaded_manifest.verify()["passed"]


def test_lazy_batches_stream_supported_plans_and_write_parquet(tmp_path):
    pytest.importorskip("pyarrow")
    from openkl.analytics.lazy import DataFrameScan, LazyFrame, col
    from openkl.storage import read_parquet, write_lazy_parquet
    source = okl.DataFrame({"x": list(range(8))})
    lazy = LazyFrame(DataFrameScan(source)).filter(col("x") >= 3).select("x").limit(4)
    parts = list(lazy.collect_batches(batch_size=2))
    assert [value for frame in parts for value in frame["x"].to_list()] == [3, 4, 5, 6]
    path = tmp_path / "streamed.parquet"
    report = write_lazy_parquet(lazy, path, batch_size=2)
    assert report["rows"] == 4
    assert read_parquet(path)["x"].to_list() == [3, 4, 5, 6]
    grouped = LazyFrame(DataFrameScan(source)).groupby("x").agg({"x": "count"})
    result = list(grouped.collect_batches(batch_size=3))
    assert sum(len(part) for part in result) == 8


def test_string_fusion_and_transfer_aware_placement():
    frame = okl.DataFrame({"name": ["  OpenKL ", "PANDAS"]})
    cleaned = frame.custom.fused_string_transform("name", ["strip", "casefold"])
    assert cleaned["name"].to_list() == ["openkl", "pandas"]
    estimate = frame.custom.estimate_device_placement(
        [{"name": "large", "rows": 1_000_000, "bytes": 100_000_000},
         {"name": "tiny", "rows": 10, "bytes": 100, "gpu_supported": False}],
        cpu_rows_per_second=100_000, gpu_rows_per_second=1_000_000,
        transfer_bytes_per_second=1_000_000_000, launch_overhead_seconds=.01)
    assert estimate["stages"][0]["recommended_device"] == "GPU"
    assert estimate["stages"][1]["recommended_device"] == "CPU"


def test_custom_expression_plugin_runs_eager_and_lazy():
    from openkl.analytics.lazy import DataFrameScan, LazyFrame, col
    name = "test_double_value"
    okl.register_expression_plugin(name, lambda series: series * 2)
    frame = okl.DataFrame({"x": [1, 3]})
    try:
        eager = frame.custom.apply_expression_plugin(name, "x", output="twice")
        assert eager["twice"].to_list() == [2, 6]
        lazy = LazyFrame(DataFrameScan(frame)).select(okl.plugin_expr(name, col("x")).alias("twice"))
        assert lazy.collect()["twice"].to_list() == [2, 6]
    finally:
        okl.unregister_expression_plugin(name)


def test_lazy_shared_subplan_is_collected_once():
    from openkl.analytics.lazy import DataFrameScan, LazyFrame, col
    source = okl.DataFrame({"x": [1, 2, 3, 4]})
    common = LazyFrame(DataFrameScan(source)).filter(col("x") > 1)
    left = common.select("x")
    right = common.filter(col("x") < 4).select("x")
    a, b = LazyFrame.collect_shared(left, right)
    assert a["x"].to_list() == [2, 3, 4]
    assert b["x"].to_list() == [2, 3]


def test_partitioned_merge_matches_checked_merge_rows_and_supports_small_budget():
    left = okl.DataFrame({"id": [1, 2, 3, 4], "a": [10, 20, 30, 40]})
    right = okl.DataFrame({"id": [1, 1, 2, 3, 4, 4], "b": [1, 2, 3, 4, 5, 6]})
    partitioned = left.custom.partitioned_merge(right, "id", max_partition_rows=2, validate="many_to_many")
    reference = left.custom.checked_merge(right, "id", max_rows=20, validate="many_to_many")
    assert sorted(zip(partitioned["id"].to_list(), partitioned["b"].to_list())) == sorted(
        zip(reference["data"]["id"].to_list(), reference["data"]["b"].to_list()))


def test_native_sql_join_and_having_execute_without_sqlite_row_fallback():
    from openkl.analytics.sql_native import try_native_sql
    left = okl.DataFrame({"id": [1, 2, 3], "team": ["a", "a", "b"]})
    right = okl.DataFrame({"left_id": [1, 2, 3], "score": [5, 9, 8]})
    tables = {"members": left, "scores": right}
    result = try_native_sql(
        "SELECT members.team, AVG(scores.score) AS avg_score FROM members "
        "JOIN scores ON members.id = scores.left_id GROUP BY members.team "
        "HAVING avg_score >= 7 ORDER BY avg_score DESC",
        tables.get, lambda: __import__("sqlite3").connect(":memory:"))
    assert result is not None
    assert result["team"].to_list() == ["b", "a"]
    assert result["avg_score"].to_list() == [8.0, 7.0]


def test_assignment_resolves_competing_candidates_without_auto_approval():
    left = {(1,): ("a", ()), (2,): ("b", ())}
    right = {(11,): ("c", ()), (12,): ("d", ())}
    review = MatchReview([
        {"left_key": (1,), "block": (), "candidates": [
            {"right_key": (11,), "score": .9}, {"right_key": (12,), "score": .8}]},
        {"left_key": (2,), "block": (), "candidates": [{"right_key": (11,), "score": .85}]},
    ], (["id"], ["id"], "name", "name", [], []), left, right, 3)
    assigned = review.assign_one_to_one()
    assert assigned["pairs"] == [((1,), (12,)), ((2,), (11,))]
    assert assigned["unmatched_left_keys"] == []
    with pytest.raises(ValueError, match="max_matrix_cells"):
        review.assign_one_to_one(max_matrix_cells=2)


def test_assignment_solver_matches_exhaustive_small_matrices():
    rng = np.random.default_rng(9)
    for _ in range(40):
        weights = rng.integers(-3, 10, size=(3, 5))
        pairs = _maximum_weight_assignment(weights)
        assert len({column for _, column in pairs}) == 3
        actual = sum(weights[row, column] for row, column in pairs)
        expected = max(sum(weights[row, column] for row, column in enumerate(option))
                       for option in permutations(range(5), 3))
        assert actual == expected


def test_ab_experiment_handles_missing_outcomes_and_unbalanced_allocation():
    df = okl.DataFrame({
        "arm": ["A"] * 20 + ["B"] * 40,
        "outcome": series([0] * 10 + [1] * 10 + [0] * 10 + [1] * 29 + [None], "outcome"),
    })
    result = df.custom.analyze_binary_experiment("arm", "outcome", control="A", treatment="B")
    assert [arm["assigned"] for arm in result["variants"]] == [20, 40]
    assert [arm["observed"] for arm in result["variants"]] == [20, 39]
    assert result["difference"] == pytest.approx(29 / 39 - .5)
    assert result["interval"][0] < result["difference"] < result["interval"][1]
    assert result["allocation"]["p_value"] == pytest.approx(.0098232745)


def test_cohort_comparison_distinguishes_partial_buckets_from_zero_activity():
    df = okl.DataFrame({"member": ["a", "a", "b", "c"], "time": [1, 24, 11, 38]})
    result = df.custom.compare_cohorts("member", "time", 10, observed_until=25, max_periods=4)
    rows = {(entry["cohort"], entry["period"]): entry for entry in result["retention"]}
    assert rows[0, 1]["retention"] == 0
    assert rows[0, 2]["coverage"] == "partial" and rows[0, 2]["retention"] is None
    assert rows[1, 2]["coverage"] == "unobserved"
    assert not any(cohort == 3 for cohort, _ in rows)


def test_funnel_handles_alternate_paths_optional_steps_and_retries():
    frame = okl.DataFrame({
        "who": ["a"] * 4 + ["b"] * 3 + ["c"] * 2,
        "at": [0, 50, 51, 53, 0, 1, 2, 0, 40],
        "event": ["view", "view", "review", "checkout", "view", "phone", "order", "view", "checkout"],
    })
    report = frame.custom.flexible_funnel("event", "at", {
        "web": ["view", {"events": ["review", "demo"], "optional": True}, "checkout"],
        "phone": ["view", "phone", "order"],
    }, by="who", within=3)
    outcomes = [entry["completion"] for entry in report["entities"]]
    assert outcomes == [{"path": "web", "positions": [1, 2, 3], "duration": 3},
                        {"path": "phone", "positions": [4, 5, 6], "duration": 2}, None]


def test_calendar_fiscal_rollups_and_comparable_business_day_prefixes():
    calendar = okl.BusinessCalendar(holidays=["2025-04-01"], fiscal_start_month=4)
    current = okl.DataFrame({"day": ["2025-03-31", "2025-04-01", "2025-04-02", "2025-04-03", "2025-04-04"],
                             "value": [10, 99, 20, 30, 40]})
    baseline = okl.DataFrame({"day": ["2025-03-03", "2025-03-04", "2025-03-05"], "value": [8, 18, 28]})
    rollup = calendar.rollup(current, on="day", value="value", period="fiscal_quarter")
    assert rollup["periods"] == [{"period": "FY2024-Q4", "sum": 10, "count": 1},
                                 {"period": "FY2025-Q1", "sum": 90, "count": 3}]
    assert rollup["nonworking_rows"] == [1]
    compared = calendar.compare_periods(current, baseline, on="day", value="value",
                                        current=("2025-03-31", "2025-04-04"),
                                        baseline=("2025-03-03", "2025-03-05"))
    assert compared["compared_days"] == 3
    assert compared["current_total"] == 60 and compared["baseline_total"] == 54
    assert compared["pairs"][1]["current_date"] == "2025-04-02"


def test_gap_filling_preserves_observations_and_explains_inserted_points():
    df = okl.DataFrame({"time": [4, 2, 0], "value": series([8, None, 0], "value")})
    grid = df.custom.fill_time_gaps("time", "value", step=1, method="linear")["points"]
    assert [entry["value"] for entry in grid] == [0, 2.0, None, 6.0, 8]
    assert [entry["source"] for entry in grid] == ["observed", "interpolated", "missing", "interpolated", "observed"]
    assert grid[3]["source_rows"] == [2, 0]
    with pytest.raises(ValueError, match="max_rows"):
        df.custom.fill_time_gaps("time", "value", step=1, max_rows=4)


def test_elapsed_time_windows_match_reference_even_with_ties_and_large_ints():
    frame = okl.DataFrame({"time": [5, 1, 2, 2, 3], "value": np.array([3, 2**60, 7, 8, 1], dtype=np.int64)})
    times = frame["time"].to_list()
    values = frame["value"].to_list()
    for include in (True, False):
        windows = frame.custom.rolling_time_summary("time", "value", window=3,
                                                   include_current=include)["windows"]
        expected = [[value for t, value in zip(times, values) if time - 3 < t and
                     (t <= time if include else t < time)] for time in times]
        assert [row["sum"] for row in windows] == [sum(items) if items else None for items in expected]
        assert [row["count"] for row in windows] == [len(items) for items in expected]


def test_float_window_retains_small_values_after_large_values_leave():
    frame = okl.DataFrame({"time": [0, 1, 2], "value": np.array([1e300, 1e-300, 0.0], dtype=np.float64)})
    windows = frame.custom.rolling_time_summary("time", "value", window=2)["windows"]
    assert [row["sum"] for row in windows] == [1e300, 1e300, 1e-300]
