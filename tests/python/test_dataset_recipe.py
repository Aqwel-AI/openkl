"""Portable recipe replay and command-line contract checks."""

import argparse
import json

import pytest

import openkl as okl
from openkl.cli import dispatch


def test_recipe_replays_join_filter_and_aggregation_on_a_fingerprint(tmp_path):
    (tmp_path / "orders.csv").write_text("customer,amount\n1,10\n2,-3\n1,7\n")
    (tmp_path / "customers.csv").write_text("customer,region\n1,west\n2,east\n")
    manifest = okl.DatasetManifest.capture(tmp_path, {"orders": "orders.csv", "customers": "customers.csv"})
    manifest.save(tmp_path / "manifest.json")
    manifest = okl.DatasetManifest.load(tmp_path / "manifest.json")
    recipe = okl.DatasetRecipe(manifest, source="orders", steps=[
        {"operation": "filter", "column": "amount", "comparison": "gt", "value": 0},
        {"operation": "join", "right": "customers", "on": "customer"},
        {"operation": "groupby", "by": "region", "aggregations": {"amount": "sum"}},
    ])
    path = tmp_path / "recipe.json"
    recipe.save(path)
    result = okl.DatasetRecipe.load(path).run(tmp_path)
    assert result["data"]["region"].to_list() == ["west"]
    assert result["data"]["amount_sum"].to_list() == [17]
    assert [step["rows"] for step in result["steps"]] == [2, 2, 1]
    with (tmp_path / "orders.csv").open("a") as stream:
        stream.write("1,7\n")
    assert manifest.verify(tmp_path)["failures"] == [{"input": "orders", "reason": "changed"}]
    with pytest.raises(ValueError, match="do not match recipe"):
        recipe.run(tmp_path)


def test_cli_contract_gate_has_useful_json_and_exit_status(tmp_path, capsys):
    source, contract = tmp_path / "orders.csv", tmp_path / "contract.json"
    source.write_text("amount\n5\n-1\n-2\n")
    contract.write_text(json.dumps({"amount": {"min": 0}}))
    args = argparse.Namespace(file=str(source), contract=str(contract), json=True,
                              max_examples=1, strict=False)
    assert dispatch("validate", args) == 1
    result = json.loads(capsys.readouterr().out)
    assert result == {"passed": False, "rows": 3, "failure_count": 2,
                      "examples": [{"column": "amount", "row": 1, "rule": "min"}]}
    source.write_text("amount\n5\n")
    assert dispatch("validate", args) == 0
    assert json.loads(capsys.readouterr().out)["passed"]


def test_file_profile_is_bounded_by_sample_budget(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "input.parquet"
    pq.write_table(pa.table({"value": list(range(1000)) + [None], "group": ["common"] * 1001}), path)
    result = okl.profile_file(path, columns=["value"], sample_size=32, batch_size=17)
    stats = result["columns"]["value"]
    assert result["rows"] == 1001
    assert stats["sample_rows"] == 32
    assert stats["null_rows"] == 1
    assert stats["distinct_estimate"] == pytest.approx(1000, rel=0.10)
    assert stats["quantiles"]["0.5"] == pytest.approx(500, abs=180)


def test_streaming_validation_writes_both_outputs_preserving_arrow_types(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    source = tmp_path / "source.parquet"
    payload = pa.table({"row": [1, 2, 3, 4], "amount": pa.array([None, -2, 3, -4], type=pa.int64())})
    pq.write_table(payload, source)
    dtype = str(okl.read_parquet(source)["row"].dtype)
    report = okl.write_validated_parquet(source, tmp_path / "output", {"amount": {"min": 0, "dtype": dtype}},
                                        batch_size=2)
    assert (report["accepted_rows"], report["rejected_rows"]) == (2, 2)
    for field, positions in (("accepted_path", [0, 2]), ("rejected_path", [1, 3])):
        assert pq.read_table(report[field]).equals(payload.take(positions))


def test_pandas_migration_comparison_can_align_keys_and_reports_exact_integers():
    pd = pytest.importorskip("pandas")
    reference = pd.DataFrame({"id": [20, 10], "value": [2**60 + 1, 42]})
    frame = okl.from_pandas(reference)
    reordered = frame.take([1, 0])
    assert reordered.custom.compare_pandas(reference, keys="id")["passed"]
    assert reordered.custom.compare_pandas(reference)["value_mismatch"]
    reference.loc[0, "value"] += 1
    delta = reordered.custom.compare_pandas(reference, keys="id", max_examples=0)
    assert delta["value_mismatch"] and not delta["passed"]
    assert not delta["value_examples"]


def test_cleaning_preview_does_not_fit_pipeline_and_detects_type_changes():
    frame = okl.DataFrame({"id": [1, 2], "value": ["3", "unknown"]})
    pipeline = okl.CleaningPipeline([{"operation": "parse_numeric", "columns": "value"}])
    preview = pipeline.preview(frame)
    assert not pipeline.is_fitted
    assert frame["value"].to_list() == ["3", "unknown"]
    assert preview["failure_count"] == 1
    assert preview["changed_dtypes"][0]["column"] == "value"
    cleaned = frame.custom.normalize_missing_tokens({"value": ["UNKNOWN"]}, casefold=True)
    assert cleaned["data"]["value"].is_null().to_list() == [0, 1]


def test_compare_cleaning_recipes_reports_downstream_totals():
    frame = okl.DataFrame({"id": [1, 2], "group": ["a", "a"], "value": ["1,234", "10"]})
    reference = frame.custom.pipeline([{"operation": "parse_numeric", "columns": "value",
                                        "thousands": ","}])
    candidate = frame.custom.pipeline([{"operation": "parse_numeric", "columns": "value",
                                        "decimal": ","}])
    report = reference.compare(candidate, frame, keys="id", by="group", totals="value")
    assert report["rows"]["changed"][0]["before"] == 1234
    assert report["rows"]["changed"][0]["after"] == pytest.approx(1.234)
    assert not report["totals"][0]["matched"]


def test_join_key_discovery_reports_overlap_and_uniqueness():
    left = okl.DataFrame({"customer_id": [2, 2, 1], "amount": [12, 20, 300]})
    right = okl.DataFrame({"customerID": [1, 2, 3]})
    candidate, = left.custom.discover_join_keys(right)["candidates"]
    assert (candidate["left"], candidate["right"]) == ("customer_id", "customerID")
    assert candidate["overlapping_values"] == 2
    assert candidate["right_unique_fraction"] == 1.0


def test_backtesting_and_label_windows_preserve_time_boundaries():
    frame = okl.DataFrame({"id": [1, 1, 1, 2, 1], "time": [8, 1, 5, 3, 10]})
    events = okl.DataFrame({"id": [1, 1, 1, 2], "happened": [6, 8, 11, 3]})
    labels = frame.custom.label_event_window(events, by="id", on="time", event_time="happened",
                                              window=3, observed_until=10)
    assert labels["labels"] == [None, False, True, False, None]
    assert labels["incomplete_rows"] == [0, 4]
    splits = frame.custom.rolling_time_splits("time", first_test=5, count=2,
                                              test_window=3, step=3, gap=2, train_window=3)
    assert splits["splits"][0]["train_positions"] == [1]
    assert splits["splits"][0]["test_positions"] == [2]
    assert splits["splits"][1]["train_positions"] == [3, 2]
    assert splits["splits"][1]["test_positions"] == [0, 4]


def test_nested_json_line_batches_and_partitioned_parquet_roundtrip(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    source = tmp_path / "data.jsonl"
    source.write_text('{"site":"us","event":{"id":1}}\n{"site":"eu","event":{"id":2}}\n'
                      '{"site":"us","event":{"id":3}}\n')
    schema = pa.schema([("site", pa.string()), ("event", pa.struct([("id", pa.int64())]))])
    reader = pa.RecordBatchReader.from_batches(schema, okl.scan_jsonl_batches(source, schema=schema))
    result = okl.write_partitioned_parquet(reader, tmp_path / "output", by="site", rows_per_file=1)
    assert result["files"] == 3
    data = pq.read_table(result["path"])
    assert sorted((row["site"], row["event"]["id"]) for row in data.to_pylist()) == [
        ("eu", 2), ("us", 1), ("us", 3)]
    source.write_text('{"site":"eu","event":{"id":2},"unexpected":true}\n')
    with pytest.raises(pa.ArrowInvalid):
        list(okl.scan_jsonl_batches(source, schema=schema))


def test_openkl_assert_frame_equal_and_schema_rename_hint():
    from openkl.testing import assert_frame_equal

    original = okl.DataFrame({"id": [2, 1], "customer_id": [10, 20]})
    same = original.take([1, 0])
    assert_frame_equal(same, original, keys="id")
    with pytest.raises(AssertionError, match="row 0"):
        assert_frame_equal(same, original)
    renamed = same.rename(columns={"customer_id": "customerID"})
    hints = renamed.custom.suggest_column_renames(original)
    suggestion, = hints["suggestions"]
    assert (suggestion["from"], suggestion["to"], suggestion["overlapping_sample_values"]) == (
        "customer_id", "customerID", 2)


def test_fixture_and_custom_bootstrap_are_reproducible():
    from openkl.testing import assert_frame_equal, make_data_fixture
    import numpy as np

    settings = {"seed": 9, "null_fraction": 0.1, "duplicate_fraction": 0.1,
                "schema_change": "add_source"}
    first = make_data_fixture(100, **settings)
    second = make_data_fixture(100, **settings)
    assert_frame_equal(first["reference"], second["reference"])
    frame = first["reference"]
    assert sum(frame["value"].is_null().to_list()) == 10
    assert frame["id"].to_list().count(0) == 11
    assert "source" in first["candidate"].columns

    values = okl.DataFrame({"g": ["a", "a", "b", "b"], "v": [1, 3, 10, 10]})
    a = values.custom.bootstrap_interval("v", np.median, by="g", seed=4, resamples=50)
    b = values.custom.bootstrap_interval("v", np.median, by="g", seed=4, resamples=50)
    assert a.to_json() == b.to_json()
    assert a["groups"][0]["estimate"] == 2
    assert a["groups"][1]["interval"] == [10, 10]


def test_weighted_summary_reports_means_and_discrete_quantiles():
    frame = okl.DataFrame({"value": [10, 20, 30, 900], "weight": [1, 3, 4, 0]})
    summary, = frame.custom.weighted_summary("value", "weight", quantiles=[0, 0.5, 1])["groups"]
    assert summary["mean"] == pytest.approx(23.75)
    assert list(summary["quantiles"].values()) == [10, 20, 30]
    assert summary["excluded"] == 1


def test_clean_recipe_publishes_output_with_lineage(tmp_path):
    source = tmp_path / "orders.csv"
    source.write_text("id,region\n1,WEST\n2,EAST\n")
    manifest = okl.DatasetManifest.capture(tmp_path, {"orders": "orders.csv"})
    recipe = okl.DatasetRecipe(manifest, source="orders", steps=[
        {"operation": "clean", "steps": [
            {"operation": "normalize_text", "columns": "region", "case": "lower"},
        ]},
        {"operation": "validate", "contract": {"region": {"allowed": ["west", "east"]}}},
    ])
    saved = tmp_path / "recipe.json"
    recipe.save(saved)
    output = tmp_path / "clean.csv"
    result = okl.DatasetRecipe.load(saved).run_to_file(tmp_path, output)
    assert okl.read_csv(output)["region"].to_list() == ["west", "east"]
    assert result["lineage"]["inputs"]["orders"]["sha256"] == okl.files.fingerprint(source)
    assert [step["operation"] for step in result["lineage"]["transformations"]] == ["clean", "validate"]
    assert result["output"]["sha256"] == okl.files.fingerprint(output)
    with pytest.raises(FileExistsError):
        recipe.run_to_file(tmp_path, output)
