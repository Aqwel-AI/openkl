"""Cross-library checks for execution reports, strict placement and disk batches."""

import asyncio
import json
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import openkl as okl

pa = pytest.importorskip("pyarrow")


def batch_pandas(plan, **kwargs):
    batches = list(plan.collect_batches(batch_size=2, spill=True, **kwargs))
    assert all(len(frame) <= 2 for frame in batches)
    return pd.concat([frame.to_pandas() for frame in batches], ignore_index=True) if batches else pd.DataFrame()


def test_analyze_executes_each_node_once_without_mutating_plan(tmp_path):
    df = okl.DataFrame({"key": ["a", "b", "a"], "value": [1., 2., 3.]})
    plan = df.lazy().filter(okl.col("value") > 1).groupby("key").agg({"value": "sum"})
    logical = plan.explain(optimized=False)
    report = plan.analyze(device="cpu")
    assert plan.explain(optimized=False) == logical
    ops = report["operations"]
    assert [item["output_rows"] for item in ops] == [3, 2, 2]
    assert ops[-1]["input_rows"] == [2]
    assert all(item["wall_ns"] >= 0 and item["peak_memory_bytes"] is None for item in ops)
    expected = df.to_pandas().query("value > 1").groupby("key").value.sum().sort_index()
    actual = report["data"].to_pandas().set_index("key").value_sum.sort_index()
    np.testing.assert_allclose(actual, expected)
    assert "output rows" in plan.explain(analyze=True, device="cpu")
    report.to_json(tmp_path / "query.json")
    assert json.loads((tmp_path / "query.json").read_text())["name"] == "query_execution"


def test_session_report_survives_next_session():
    with okl.profile() as first:
        okl.profiler.record_profile_event("first", [2], duration_ns=5)
    with okl.profile() as second:
        okl.profiler.record_profile_event("second", [3], duration_ns=6)
    assert [item["op_name"] for item in first.execution_report()["operations"]] == ["first"]
    assert [item["op_name"] for item in second.events()] == ["second"]
    first.events()[0]["op_name"] = "changed"
    assert first.events()[0]["op_name"] == "first"
    with okl.profile():
        with pytest.raises(RuntimeError, match="nested"):
            with okl.profile():
                pass


@pytest.mark.parametrize("how", ["inner", "left", "right", "outer", "cross"])
def test_spilled_join_matches_pandas(how, tmp_path):
    left = pd.DataFrame({"key": np.array([2., 1., np.nan, 1.]), "label": ["b", "a", "null", "again"]})
    right = pd.DataFrame({"key": np.array([1., np.nan, 1., 4.]), "label": ["x", "n", "y", "z"]})
    a, b = okl.DataFrame.from_arrow(pa.Table.from_pandas(left, preserve_index=False)), okl.DataFrame.from_arrow(pa.Table.from_pandas(right, preserve_index=False))
    plan = a.lazy().join(b.lazy(), on="key" if how != "cross" else None, how=how)
    actual = batch_pandas(plan, temp_dir=tmp_path)
    expected = left.merge(right, on="key" if how != "cross" else None, how=how, sort=False)
    # Outer join ordering differs across pandas releases; compare row content.
    cols = sorted(expected.columns)
    def normalized(data):
        data = data[cols].sort_values(cols).reset_index(drop=True).astype(object)
        return data.where(pd.notna(data), None)
    pd.testing.assert_frame_equal(normalized(actual), normalized(expected), check_dtype=False)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("func", ["sum", "count", "mean", "min", "max"])
def test_spilled_groupby_nulls_and_many_groups(func, tmp_path):
    source = pd.DataFrame({"key": ["a", "a", "b", "c", None, "d"],
                           "value": [1., np.nan, np.nan, 7., 99., -1.]})
    plan = okl.DataFrame.from_arrow(pa.Table.from_pandas(source, preserve_index=False)).lazy().groupby("key").agg({"value": func})
    actual = batch_pandas(plan, memory_budget_bytes=1024, temp_dir=tmp_path).set_index("key")[f"value_{func}"]
    expected = source.groupby("key").value.agg(func)
    np.testing.assert_allclose(actual.sort_index(), expected.sort_index(), equal_nan=True)
    assert not list(tmp_path.iterdir())


def test_spilled_composite_join_pipeline_and_limits(tmp_path):
    left = okl.DataFrame({"k": [1, 1, 2, 3], "j": [0, 1, 0, 0], "v": [2., 4., 6., 8.]})
    right = okl.DataFrame({"k": [1, 2, 3], "j": [0, 0, 0], "category": ["a", "a", "b"]})
    plan = (left.lazy().join(right, on=["k", "j"]).filter(okl.col("v") > 0)
            .groupby("category").agg({"v": "sum"}).sort("v_sum", ascending=False).limit(1))
    actual = batch_pandas(plan, temp_dir=tmp_path)
    assert actual.category.tolist() == ["a"] and actual.v_sum.tolist() == [8.]
    # Each limit has independent state, including filters between them.
    limited = left.lazy().limit(3).filter(okl.col("v") > 2).limit(1)
    assert batch_pandas(limited, temp_dir=tmp_path).v.tolist() == [4.]
    assert not list(tmp_path.iterdir())


def test_spill_cleanup_on_close_and_budget_error(tmp_path):
    plan = okl.DataFrame({"key": [1] * 10, "value": list(range(10))}).lazy().sort("value")
    iterator = plan.collect_batches(batch_size=2, spill=True, temp_dir=tmp_path)
    assert len(next(iterator)) == 2
    assert list(tmp_path.iterdir())
    iterator.close()
    assert not list(tmp_path.iterdir())
    with pytest.raises(MemoryError, match="batch payload"):
        list(plan.collect_batches(batch_size=10, spill=True, memory_budget_bytes=1, temp_dir=tmp_path))
    assert not list(tmp_path.iterdir())


def test_parquet_scan_batches_with_hive_columns(tmp_path):
    import pyarrow.parquet as pq
    for year in (2024, 2025):
        folder = tmp_path / f"year={year}"
        folder.mkdir()
        pq.write_table(pa.table({"value": [1., 2., 3.]}), folder / "part.parquet", row_group_size=1)
    plan = okl.scan_parquet(str(tmp_path)).filter(okl.col("year") == 2025)
    batches = list(plan.collect_batches(batch_size=2))
    assert sum(map(len, batches)) == 3
    assert all(set(batch["year"].to_list()) == {2025} for batch in batches)
    assert batch_pandas(plan.groupby("year").agg({"value": "sum"})).value_sum.tolist() == [6.]


def test_strict_unavailable_and_cpu_restoration():
    with pytest.raises(ValueError, match="explicit"):
        okl.device("auto", strict=True)
    unavailable = [d for d in ("metal", "cuda", "hip") if not getattr(okl, f"is_{d}_available")()]
    for target in unavailable:
        with pytest.raises(RuntimeError, match="unavailable|rebuilding"):
            with okl.device(target, strict=True):
                pytest.fail("unavailable backend was accepted")
    with okl.device("cpu", strict=True):
        assert okl.get_device() == "cpu"
        np.testing.assert_array_equal((okl.array([1., 2.]) + okl.array([3., 4.])).to_numpy(), [4., 6.])
    assert not okl._openkl.get_strict_device()


def test_strict_gpu_native_and_rejected_cpu_paths():
    targets = [d for d in ("metal", "cuda", "hip") if getattr(okl, f"is_{d}_available")()]
    if not targets:
        pytest.skip("No qualified GPU runtime on this machine")
    with okl.device(targets[0], strict=True):
        a = okl.array(np.array([1., 2.], dtype=np.float32), device=targets[0])
        np.testing.assert_array_equal((a + a).to_numpy(), [2., 4.])
        with pytest.raises(RuntimeError, match="Strict device"):
            a.sin()
        with pytest.raises(RuntimeError, match="Strict device"):
            a.sum()
        bad = okl.array(np.array([1, 2], dtype=np.int64), device=targets[0])
        with pytest.raises(RuntimeError, match="Strict device"):
            bad + bad
        frame = okl.DataFrame({"x": [1, 2]})
        with pytest.raises(RuntimeError, match="Strict device"):
            frame.groupby("x")
        with pytest.raises(RuntimeError, match="Strict device"):
            frame.lazy().collect()
    assert not okl._openkl.get_strict_device()


def test_strict_policy_guards_without_gpu_hardware(monkeypatch):
    # Simulate only Python's availability preflight. The native dispatcher must
    # still reject an unsupported int64 GPU kernel; no GPU success is inferred.
    monkeypatch.setattr(okl._openkl, "is_metal_available", lambda: True)
    a = okl.array(np.array([1, 2], dtype=np.int64), device="cpu")
    frame = okl.DataFrame({"x": [1, 2]})
    with okl.device("metal", strict=True):
        with pytest.raises(RuntimeError, match="Strict device"):
            a + a
        with pytest.raises(RuntimeError, match="Strict device"):
            a.sin()
        with pytest.raises(RuntimeError, match="Strict device"):
            frame.groupby("x")
        with pytest.raises(RuntimeError, match="Strict device"):
            frame.custom
        with pytest.raises(RuntimeError, match="Strict device"):
            okl.sql("SELECT SUM(x) FROM frame", frame=frame)
        with okl.device("cpu", strict=True):
            np.testing.assert_array_equal((a + a).to_numpy(), [2, 4])
        with pytest.raises(RuntimeError, match="Strict device"):
            a.sum()
    assert not okl._openkl.get_strict_device()


def test_strict_async_policies_restore_across_tasks(monkeypatch):
    monkeypatch.setattr(okl._openkl, "is_metal_available", lambda: True)
    a = okl.array(np.array([1, 2], dtype=np.int64), device="cpu")
    async def strict_worker():
        async with okl.device("metal", strict=True):
            for _ in range(3):
                await asyncio.sleep(0)
                with pytest.raises(RuntimeError, match="Strict device"):
                    a.sum()
    async def cpu_worker():
        async with okl.device("cpu"):
            for _ in range(3):
                await asyncio.sleep(0)
                np.testing.assert_array_equal((a + a).to_numpy(), [2, 4])
    async def run():
        await asyncio.gather(strict_worker(), cpu_worker())
    asyncio.run(run())
    assert not okl._openkl.get_strict_device()


def test_nonspill_grouping_and_independent_limits():
    source = okl.DataFrame.from_arrow(pa.table({"key": ["a", "a", "b", None], "value": [1., None, None, 99.]}))
    for func, expected in (("sum", [1., 0.]), ("mean", [1., np.nan]), ("count", [1, 0]),
                           ("min", [1., np.nan]), ("max", [1., np.nan])):
        plan = source.lazy().groupby("key").agg({"value": func})
        batches = list(plan.collect_batches(batch_size=1))
        actual = pd.concat([frame.to_pandas() for frame in batches], ignore_index=True)
        assert actual.key.tolist() == ["a", "b"]
        np.testing.assert_allclose(actual[f"value_{func}"], expected, equal_nan=True)
    plan = source.lazy().limit(3).filter(okl.col("value") > 0).limit(1)
    assert sum(map(len, plan.collect_batches(batch_size=2))) == 1
    with pytest.raises(MemoryError, match="spill=True"):
        list(source.lazy().groupby("key").agg({"value": "sum"}).collect_batches(memory_budget_bytes=100))


def test_showcase_exports_verified_linked_artifacts(tmp_path):
    script = Path(__file__).resolve().parents[2] / "examples" / "15_revenue_audit_showcase.py"
    comparison, execution = runpy.run_path(str(script))["run_showcase"](tmp_path)
    assert {row["group"]: row["delta"] for row in comparison["groups"]} == {("east",): -80, ("north",): 9}
    assert (tmp_path / "index.html").is_file()
    assert (tmp_path / "changes.html").is_file()
    assert len(execution["stages"]) == 7
    assert pd.read_csv(tmp_path / "after-rejected.csv").order_id.tolist() == [5]
    assert json.loads((tmp_path / "query.json").read_text())["name"] == "query_execution"


def test_strict_numpy_helpers_reject_unqualified_kernels(monkeypatch):
    monkeypatch.setattr(okl._openkl, "is_metal_available", lambda: True)
    a = okl.array(np.array([1, 2], dtype=np.int64), device="cpu")
    with okl.device("metal", strict=True):
        with pytest.raises(RuntimeError, match="Strict device"):
            okl.numpy.concatenate([a, a])
        with pytest.raises(RuntimeError, match="Strict device"):
            okl.numpy.sin(a)


def test_csv_projection_budget_and_headerless_names(tmp_path):
    from openkl.analytics.lazy import scan_csv
    path = tmp_path / "wide.csv"
    path.write_text("value,unused\n1," + "x" * 200 + "\n2," + "y" * 200 + "\n")
    query = scan_csv(path).select("value")
    logical = query.explain(optimized=False)
    batches = list(query.collect_batches(batch_size=1, memory_budget_bytes=16))
    assert [value for frame in batches for value in frame["value"].to_list()] == [1, 2]
    assert query.explain(optimized=False) == logical
    path = tmp_path / "no-header.csv"
    path.write_text("1,a\n2,b\n")
    batches = list(scan_csv(path, has_header=False).select("col_0").collect_batches(batch_size=1))
    assert [value for frame in batches for value in frame["col_0"].to_list()] == [1, 2]


def test_spilled_parquet_sink_and_exact_integers(tmp_path):
    from openkl.storage import write_lazy_parquet
    import pyarrow.parquet as pq
    source = okl.DataFrame.from_arrow(pa.table({"key": ["a", "a", "b"],
        "value": pa.array([2**60 + 1, 2, 7], type=pa.int64())}))
    query = source.lazy().groupby("key").agg({"value": "sum"})
    spill_dir = tmp_path / "spill"
    spill_dir.mkdir()
    path = tmp_path / "result.parquet"
    report = write_lazy_parquet(query, path, spill=True, batch_size=1, temp_dir=spill_dir)
    assert report["rows"] == 2
    assert pq.read_table(path).to_pydict() == {"key": ["a", "b"], "value_sum": [2**60 + 3, 7]}
    assert not list(spill_dir.iterdir())
