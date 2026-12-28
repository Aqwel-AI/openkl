"""CPU batch pipeline checks against independently constructed rows."""
import pytest
import pyarrow as pa
import pyarrow.parquet as pq
import openkl as okl
from openkl.analytics.lazy import scan_csv
from openkl.analytics.expr import Expr


@pytest.mark.parametrize("size", [1, 2, 3, 64])
@pytest.mark.parametrize("source", ["frame", "csv", "parquet"])
def test_pipeline(tmp_path, monkeypatch, size, source):
    values = [None, -1, 2, 3, 4, 5, 6, 7]
    labels = ["α", "b", "c", "d", "e", "f", "g", "h"]
    table = pa.table({"x": values, "label": labels})
    if source == "frame":
        base = okl.DataFrame.from_arrow(table).lazy()
    elif source == "csv":
        path = tmp_path / "data.csv"
        path.write_text("x,label\n,α\n-1,b\n2,c\n3,d\n4,e\n5,f\n6,g\n7,h\n")
        base = scan_csv(path)
    else:
        path = tmp_path / "data.parquet"
        pq.write_table(table, path, row_group_size=2)
        base = okl.scan_parquet(str(path))
    x = okl.col("x")
    plan = (base.limit(7).with_columns((x + 1).alias("x"), (x * 3).alias("v"))
            .filter((x > 2) & (okl.col("label") != "d"))
            .select("label", "x", okl.col("v").alias("triple")).limit(3))
    monkeypatch.setattr(Expr, "evaluate", lambda *args: pytest.fail("Python expression execution"))
    for _ in range(2):
        batches = list(plan.collect_batches(engine="native", batch_size=size))
        assert all(0 < len(b) <= size for b in batches)
        assert [r for b in batches for r in b.to_arrow().to_pylist()] == [
            {"label": labels[i], "x": values[i] + 1, "triple": values[i] * 3}
            for i in (2, 4, 5)]


def test_exact_nulls_alias_and_early_stop():
    table = pa.table({"x": [None, 2**60 + 1, 2**63 - 1], "z": ["雪", None, ""]})
    df = okl.DataFrame.from_arrow(table)
    plan = df.lazy().limit(2).select((okl.col("x") + 1).alias("v"), okl.col("z").alias("s"))
    batch, = plan.collect_batches(engine="native")
    assert batch.to_arrow().to_pydict() == {"v": [None, 2**60 + 2], "s": ["雪", None]}
    assert df.to_arrow().equals(table)
    bad = df.lazy().select((okl.col("x") + 1).alias("v"))
    it = bad.collect_batches(engine="native", batch_size=2)
    assert len(next(it)) == 2
    with pytest.raises(OverflowError):
        next(it)


def test_empty_and_limits():
    base = okl.DataFrame({"x": [1, 2, 3, 4]}).lazy()
    for plan in [base.limit(0), base.limit(2).filter(okl.col("x") > 2),
                 okl.DataFrame.from_arrow(pa.table({"x": pa.array([], pa.int64())})).lazy()]:
        assert list(plan.collect_batches(engine="native", batch_size=1)) == []


def test_unsupported():
    base = okl.DataFrame({"x": [1, 2]}).lazy()
    for plan in [base.sort("x"), base.select(okl.col("x").sum())]:
        with pytest.raises(NotImplementedError):
            list(plan.collect_batches(engine="native"))
    for options in [{"spill": True}, {"memory_budget_bytes": 1024}]:
        with pytest.raises(NotImplementedError):
            list(base.collect_batches(engine="native", **options))
    with pytest.raises(ValueError, match="engine"):
        list(base.collect_batches(engine="unknown"))


def test_limit_closes_file_source_without_read_ahead(monkeypatch, tmp_path):
    import openkl.storage.arrow_batches as arrow_batches
    path = tmp_path / "data.parquet"
    pq.write_table(pa.table({"x": list(range(12))}), path, row_group_size=2)
    original = arrow_batches.type_from_arrow
    sizes = []

    def record(table, **options):
        sizes.append(len(table))
        return original(table, **options)

    monkeypatch.setattr(arrow_batches, "type_from_arrow", record)
    plan = okl.scan_parquet(str(path)).limit(3)
    assert [len(b) for b in plan.collect_batches(engine="native", batch_size=2)] == [2, 1]
    assert sizes == [2, 2]


def test_in_memory_cursor_avoids_arrow_and_skips_empty_batches(monkeypatch):
    base = okl.DataFrame({"x": list(range(10000))}).lazy()
    monkeypatch.setattr(okl.DataFrame, "to_arrow", lambda self: pytest.fail("Arrow conversion"))
    plan = base.filter(okl.col("x") >= 9997).select("x")
    assert [v for b in plan.collect_batches(engine="native", batch_size=32)
            for v in b["x"].to_list()] == [9997, 9998, 9999]
