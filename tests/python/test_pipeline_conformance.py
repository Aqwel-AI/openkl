"""Independent checks across CPU execution boundaries."""
import gc
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import numpy as np
import pytest

import openkl as okl
from openkl.analytics import sql_native
from openkl.analytics.lazy import scan_csv
from openkl.analytics.sql import _create_engine_connection

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


def test_sql_nulls_and_exact_integers_round_trip():
    rows = [(None, None, None), (2**60 + 1, "", 0.), (0, "雪", 1.25)]
    data = pa.table(dict(zip(("x", "label", "amount"), zip(*rows))))
    df = okl.DataFrame.from_arrow(data)
    with closing(sqlite3.connect(":memory:")) as db:
        df.to_sql("saved", db)
        assert db.execute("SELECT * FROM saved ORDER BY rowid").fetchall() == rows
        assert okl.read_sql("SELECT * FROM saved ORDER BY rowid", db).to_arrow().equals(data)
    query = "SELECT count(x) AS n, count(label) AS labels, count(*) AS total FROM t"
    assert sql_native.try_native_sql(query, {"t": df}.get, _create_engine_connection) is None
    assert okl.sql(query, t=df).to_arrow().to_pydict() == {"n": [2], "labels": [2], "total": [3]}
    assert okl.sql("SELECT * FROM t ORDER BY rowid", t=df).to_arrow().equals(data)
    result = okl.sql("SELECT x FROM t WHERE x IS NULL", t=df)
    assert result["x"].to_arrow().to_pylist() == [None]


@pytest.mark.parametrize("query", [
    "SELECT k, SUM(v) AS total FROM t GROUP BY k ORDER BY k",
    "SELECT v FROM t WHERE v >= 0 ORDER BY v DESC LIMIT 2",
])
def test_native_sql_against_independent_sqlite(query):
    rows = [(1, 4), (2, 0), (1, -3), (2, 20)]
    t = okl.DataFrame({"k": np.array([1, 2, 1, 2]), "v": np.array([4, 0, -3, 20])})
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE t(k INTEGER, v INTEGER)")
        db.executemany("INSERT INTO t VALUES (?, ?)", rows)
        expected = db.execute(query).fetchall()
    result = sql_native.try_native_sql(query, {"t": t}.get, _create_engine_connection)
    assert result is not None
    assert list(zip(*result.to_arrow().to_pydict().values())) == expected


@pytest.mark.parametrize("source", ["frame", "csv", "parquet"])
@pytest.mark.parametrize("size", [1, 2, 3, 32])
def test_computed_columns_across_scan_and_spill_boundaries(tmp_path, source, size):
    table = pa.table({"v": [1, None, 2, 5, 3, 7], "k": list("abcdef")})
    if source == "csv":
        path = tmp_path / "input.csv"
        path.write_text("v,k\n1,a\n,b\n2,c\n5,d\n3,e\n7,f\n")
        base = scan_csv(path)
    elif source == "parquet":
        path = tmp_path / "input.parquet"
        pq.write_table(table, path, row_group_size=2)
        base = okl.scan_parquet(str(path))
    else:
        base = okl.DataFrame.from_arrow(table).lazy()
    plan = (base.with_columns((okl.col("v") + 1).alias("derived"))
            .limit(5).filter(okl.col("derived") > 2).select("derived", "k").limit(2))
    expected = [{"derived": 3, "k": "c"}, {"derived": 6, "k": "d"}]
    for spill in (False, True):
        query = plan.sort("derived", ascending=False) if spill else plan
        batches = list(query.collect_batches(batch_size=size, spill=spill, temp_dir=tmp_path))
        assert all(0 < len(batch) <= size for batch in batches)
        assert all(batch.columns == ["derived", "k"] for batch in batches)
        assert [r for b in batches for r in b.to_arrow().to_pylist()] == (expected[::-1] if spill else expected)
    assert not list(tmp_path.glob("openkl-spill-*"))


def test_parallel_branches_preserve_source_order_and_ownership():
    source = pa.table({"z": [1, 2, 3], "a": ["", None, "雪"]})
    base = okl.DataFrame.from_arrow(source).lazy()
    branches = [base.filter(okl.col("z") >= 2), base.select("a")] * 8
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda plan: plan.collect(device="cpu").to_arrow(), branches))
    del base, branches
    gc.collect()
    for i, result in enumerate(results):
        assert result.equals(source.select(["a"]) if i % 2 else source.slice(1))


@pytest.mark.parametrize("operation", ["mod", "truediv", "mul", "add", "sub"])
def test_float64_series_and_native_expressions_match_numpy(operation):
    import operator
    from openkl import _openkl

    op = getattr(operator, operation)
    x = np.array([-5., 5., 0., 5., 1e-308, 1e308, 0., np.inf, 1., np.nan])
    y = np.array([2., -2., 0., -0., 1e10, 1e10, -1., 2., -np.inf, 4.])
    df = okl.DataFrame({"x": x, "y": y}, device="cpu")
    with np.errstate(all="ignore"):
        expected = op(x, y)
    expr = op(okl.col("x"), okl.col("y")).alias("result").to_cpp_expr()
    native = okl.DataFrame(_openkl.table_select(df._tbl, [expr]))
    for result in (op(df["x"], df["y"]), native["result"]):
        actual = result.to_numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0, equal_nan=True)
        np.testing.assert_array_equal(np.signbit(actual[expected == 0]), np.signbit(expected[expected == 0]))


@pytest.mark.parametrize("dtype", [np.int32, np.int64])
def test_integer_remainders_at_signed_boundaries(dtype):
    from openkl import _openkl
    limits = np.iinfo(dtype)
    x = np.array([limits.min, limits.max - 1, -5, 5, 0], dtype=dtype)
    y = np.array([-1, limits.max, 2, -2, 0], dtype=dtype)
    df = okl.DataFrame({"x": x, "y": y}, device="cpu")
    expr = (okl.col("x") % okl.col("y")).alias("r").to_cpp_expr()
    native = okl.DataFrame(_openkl.table_select(df._tbl, [expr]))
    with np.errstate(all="ignore"):
        expected = x % y
        np.testing.assert_array_equal((df["x"] % df["y"]).to_numpy(), expected)
        np.testing.assert_array_equal(native["r"].to_numpy(), expected)
        np.testing.assert_array_equal((df["x"] % int(limits.max)).to_numpy(), x % limits.max)
        np.testing.assert_array_equal((int(limits.max) % df["y"]).to_numpy(), limits.max % y)
    with pytest.raises(ValueError, match="integral"):
        df["x"] % 0.5


@pytest.mark.parametrize("zone", ["UTC", "America/New_York", "Asia/Yerevan"])
def test_timezone_import_preserves_instants_across_dst_boundary(zone):
    seconds = [0, 1636263000, None, 1636266600]
    array = pa.array(seconds, type=pa.int64()).cast(pa.timestamp("s", tz=zone)).slice(1)
    result = okl.Series.from_arrow(array).to_arrow()
    assert result.cast(pa.int64()).to_pylist() == [1636263000000000000, None, 1636266600000000000]
