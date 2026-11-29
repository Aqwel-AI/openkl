"""Regression tests for the native fast paths.

Covers the radix argsort, typed null counting, dense/string group ids, the
native SQL subset, hash-based key factorization in custom workflows, the
column summary used by ``profile_data``, and native key gathering in
``checked_merge``. Each test compares the fast path with an independent
reference (pandas, NumPy, or the original SQLite/np.unique path).
"""

import importlib
import math

import numpy as np
import pytest

import openkl as okl
from openkl import _openkl
from openkl.analytics import sql_native
from openkl.analytics.custom import _utils
from openkl.analytics.custom.reports import encode
from openkl.core.series import Series

pd = pytest.importorskip("pandas")
sql_module = importlib.import_module("openkl.analytics.sql")


def _column_equal(a, b):
    if str(a.dtype) != str(b.dtype) or len(a) != len(b):
        return False
    na = np.asarray(a.is_null().to_numpy(), dtype=bool)
    nb = np.asarray(b.is_null().to_numpy(), dtype=bool)
    if not np.array_equal(na, nb):
        return False
    for i, (x, y) in enumerate(zip(a.to_list(), b.to_list())):
        if na[i]:
            continue
        if x != y and not (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y)):
            return False
    return True


def _frame_equal(a, b):
    return a.columns == b.columns and all(_column_equal(a[c], b[c]) for c in a.columns)


# --------------------------------------------------------------------------
# Radix argsort
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sort_frame():
    rng = np.random.default_rng(1)
    n = 20_000  # above the radix threshold
    f64 = np.where(rng.random(n) < 0.05, np.nan, rng.integers(-20, 20, n) * 0.5)
    f64[:10] = -0.0
    cols = {
        "i64": rng.integers(-50, 50, n),
        "i32": rng.integers(-5, 5, n).astype(np.int32),
        "f64": f64,
        "f32": rng.normal(size=n).astype(np.float32),
        "u8": rng.integers(0, 4, n).astype(np.uint8),
        "b": rng.random(n) < 0.5,
    }
    return okl.DataFrame(cols), pd.DataFrame(cols)


@pytest.mark.parametrize("by,ascending", [
    (["i64"], [True]), (["i64"], [False]), (["f64"], [True]), (["f64"], [False]),
    (["f32"], [True]), (["i32", "f64"], [True, False]),
    (["b", "u8", "i64"], [False, True, False]), (["u8", "f64", "i32"], [True, True, True]),
])
def test_radix_argsort_matches_pandas_stable_nan_last(sort_frame, by, ascending):
    frame, reference = sort_frame
    got = np.asarray(_openkl.argsort(frame._tbl, by, ascending), dtype=np.int64)
    ref = reference.copy()
    ref["f64"] = ref["f64"].replace(-0.0, 0.0)  # -0.0 and 0.0 compare equal
    expected = ref.sort_values(by, ascending=ascending, kind="stable", na_position="last").index.to_numpy()
    np.testing.assert_array_equal(got, expected)


def test_small_inputs_keep_comparison_sort():
    frame = okl.DataFrame({"x": [3, 1, 2]})
    assert list(_openkl.argsort(frame._tbl, ["x"], [True])) == [1, 2, 0]


def test_sort_values_extreme_int64():
    values = np.array([np.iinfo(np.int64).max, np.iinfo(np.int64).min, 0, -1, 1] * 1000, dtype=np.int64)
    out = okl.DataFrame({"x": values}).sort_values("x")["x"].to_numpy()
    np.testing.assert_array_equal(out, np.sort(values, kind="stable"))


# --------------------------------------------------------------------------
# null_count
# --------------------------------------------------------------------------

def test_null_count_counts_bitmap_and_nan():
    floats = Series(np.array([1.0, np.nan, 3.0, np.nan]))
    assert floats.null_count() == 2
    ints = Series(np.arange(10, dtype=np.int64))
    assert ints.null_count() == 0
    mask = Series(np.array([0, 1, 0, 0, 1, 0, 0, 0, 0, 1], dtype=bool))
    masked = Series(_openkl.set_null_mask(ints._col, mask._col))
    assert masked.null_count() == 3
    masked_float = Series(_openkl.set_null_mask(Series(np.array([np.nan, 1.0, 2.0])) ._col,
                                                Series(np.array([0, 1, 0], dtype=bool))._col))
    assert masked_float.null_count() == 2  # one NaN, one masked


# --------------------------------------------------------------------------
# Group ids
# --------------------------------------------------------------------------

def test_dense_integer_groups_first_appearance_order():
    keys = np.array([5, -3, 5, 7, -3, -3, 9], dtype=np.int64)
    values = np.arange(7, dtype=np.float64)
    result = okl.DataFrame({"k": keys, "v": values}).groupby("k").agg({"v": "sum"})
    expected = pd.DataFrame({"k": keys, "v": values}).groupby("k", sort=False)["v"].sum()
    assert result["k"].to_list() == list(expected.index)
    np.testing.assert_allclose(result["v_sum"].to_numpy(), expected.to_numpy())


def test_string_groups_first_appearance_order():
    rng = np.random.default_rng(2)
    keys = np.asarray([f"s{i}" for i in range(300)])[rng.integers(0, 300, 50_000)]
    values = rng.random(len(keys))
    result = okl.DataFrame({"s": keys, "v": values}).groupby("s").agg({"v": "sum"})
    expected = pd.DataFrame({"s": keys, "v": values}).groupby("s", sort=False)["v"].sum()
    assert result["s"].to_list() == list(expected.index)
    np.testing.assert_allclose(result["v_sum"].to_numpy(), expected.to_numpy())


def test_group_array_accessors_match_list_properties():
    gb = _openkl.GroupBy(okl.DataFrame({"k": [3, 1, 3, 2]})._tbl, ["k"])
    assert gb.group_ids_array().tolist() == list(gb.group_ids)
    assert gb.group_sizes_array().tolist() == list(gb.group_sizes)


# --------------------------------------------------------------------------
# Native SQL subset
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sql_tables():
    rng = np.random.default_rng(3)
    n = 5000
    t = okl.DataFrame({
        "k": rng.integers(0, 7, n),
        "g": np.array(["x", "y", "z"], dtype=object)[rng.integers(0, 3, n)],
        "v": rng.integers(-100, 100, n) * 0.25,
        "i": rng.integers(-1000, 1000, n).astype(np.int32),
        "b": rng.random(n) < 0.3,
        "Amount": rng.random(n),
    })
    nan_t = okl.DataFrame({"x": np.array([1.0, np.nan, 3.0]), "k": np.array([1, 1, 2])})
    return {"t": t, "nan_t": nan_t}


NATIVE_QUERIES = [
    "SELECT k, SUM(v) AS s, COUNT(*) AS n, AVG(i) a FROM t GROUP BY k",
    "SELECT k, g, SUM(i), MIN(v), MAX(v), COUNT(v) FROM t GROUP BY k, g ORDER BY 3 DESC, k LIMIT 5",
    "SELECT g, COUNT(*) FROM t WHERE v > 3 AND (i < 0 OR g = 'z') GROUP BY g",
    "SELECT g, count(*) c FROM t GROUP BY g ORDER BY c DESC",
    "select k, sum(b) from t where not k = 3 group by k order by sum(b) desc",
    "SELECT SUM(v), AVG(v), MIN(i), MAX(i), COUNT(*) FROM t WHERE i >= -10",
    "SELECT COUNT(*) FROM t",
    "SELECT k, v, g FROM t WHERE v <= -20 ORDER BY v DESC, k LIMIT 7",
    "SELECT * FROM t WHERE g <> 'x' AND k = 2 LIMIT 10",
    "SELECT amount FROM t ORDER BY i LIMIT 4",
    "SELECT k FROM t WHERE k > 100",
    "SELECT k, SUM(v) FROM t WHERE k > 100 GROUP BY k",
    "SELECT b, i FROM t LIMIT 3;",
]

FALLBACK_QUERIES = [
    "SELECT k, SUM(v) FROM t GROUP BY k HAVING SUM(v) > 0",
    "SELECT DISTINCT g FROM t",
    "SELECT k, v*2 AS d FROM t LIMIT 3",
    "SELECT SUM(x), COUNT(x) FROM nan_t",
    "SELECT k, SUM(x) FROM nan_t GROUP BY k",
    "SELECT SUM(v) FROM t WHERE k > 100",
    "SELECT g, MAX(g) FROM t GROUP BY g",
    "SELECT k FROM t WHERE g = 3",
]


def _sqlite_only(query, tables, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(sql_native, "try_native_sql", lambda *args: None)
        return okl.sql(query, **tables)


@pytest.mark.parametrize("query", NATIVE_QUERIES)
def test_native_sql_matches_sqlite(query, sql_tables, monkeypatch):
    assert sql_native.try_native_sql(query, sql_tables.get, sql_module._create_engine_connection) is not None
    assert _frame_equal(okl.sql(query, **sql_tables), _sqlite_only(query, sql_tables, monkeypatch))


@pytest.mark.parametrize("query", FALLBACK_QUERIES)
def test_unsupported_sql_falls_back_to_sqlite(query, sql_tables, monkeypatch):
    assert sql_native.try_native_sql(query, sql_tables.get, sql_module._create_engine_connection) is None
    assert _frame_equal(okl.sql(query, **sql_tables), _sqlite_only(query, sql_tables, monkeypatch))


def test_native_sql_keeps_sqlite_errors(sql_tables):
    with pytest.raises(ValueError, match="no such column"):
        okl.sql("SELECT nope FROM t", **sql_tables)


def test_native_sql_rejects_int_sum_that_could_lose_precision():
    big = okl.DataFrame({"k": [1, 1], "x": np.array([2 ** 52, 2 ** 52], dtype=np.int64)})
    query = "SELECT k, SUM(x) FROM big GROUP BY k"
    assert sql_native.try_native_sql(query, {"big": big}.get, sql_module._create_engine_connection) is None
    assert okl.sql(query, big=big)["SUM(x)"].to_list() == [2 ** 53]


# --------------------------------------------------------------------------
# Custom workflow key paths
# --------------------------------------------------------------------------

def _without_native_factorize(fn, monkeypatch):
    fast = fn()
    with monkeypatch.context() as patch:
        patch.setattr(_utils, "_factor_keys_native", lambda frames: None)
        slow = fn()
    return fast, slow


@pytest.fixture(scope="module")
def join_frames():
    rng = np.random.default_rng(0)
    n = 3000
    left = okl.DataFrame({"g": np.asarray([f"g{i % 40}" for i in range(n)]), "k": rng.integers(0, 500, n),
                          "w": rng.integers(-2 ** 40, 2 ** 40, n), "x": rng.random(n)})
    right = okl.DataFrame({"g": np.asarray([f"g{i}" for i in range(45)]), "k": np.arange(45) * 3,
                           "w": rng.integers(-2 ** 40, 2 ** 40, 45), "y": np.arange(45.0)})
    return left, right


@pytest.mark.parametrize("how", ["inner", "left", "right", "outer"])
@pytest.mark.parametrize("on", [["g"], ["k"], ["w"], ["g", "k"]])
def test_checked_merge_fast_keys_match_np_unique(join_frames, how, on, monkeypatch):
    left, right = join_frames
    fast, slow = _without_native_factorize(
        lambda: left.custom.checked_merge(right, on, how=how, validate="many_to_many"), monkeypatch)
    assert _frame_equal(fast["data"], slow["data"])
    for key in ("rows", "unmatched_left", "unmatched_right"):
        assert encode(fast[key]) == encode(slow[key])
    np.testing.assert_array_equal(fast["left_positions"], slow["left_positions"])
    np.testing.assert_array_equal(fast["right_positions"], slow["right_positions"])


def test_checked_merge_outer_coalesces_string_keys():
    left = okl.DataFrame({"g": np.asarray(["a", "b"]), "x": [1.0, 2.0]})
    right = okl.DataFrame({"g": np.asarray(["b", "c"]), "y": [3.0, 4.0]})
    result = left.custom.checked_merge(right, "g", how="outer", validate="one_to_one")
    assert result["data"]["g"].to_list() == ["a", "b", "c"]


@pytest.mark.parametrize("key", ["id", "w"])
def test_compare_rows_fast_keys_match_np_unique(key, monkeypatch):
    rng = np.random.default_rng(4)
    n = 3000
    current = okl.DataFrame({"id": np.arange(n), "w": rng.integers(-2 ** 40, 2 ** 40, n), "x": rng.random(n)})
    reference = okl.DataFrame({"id": np.arange(n)[::-1] + 5, "w": current["w"].to_numpy()[::-1],
                               "x": np.where(rng.random(n) < 0.1, 9.0, current["x"].to_numpy()[::-1])})
    fast, slow = _without_native_factorize(
        lambda: current.custom.compare_rows(reference, key, columns="x"), monkeypatch)
    assert encode(fast) == encode(slow)


def test_compare_rows_rejects_duplicate_keys():
    frame = okl.DataFrame({"id": [1, 1, 2], "x": [1.0, 2.0, 3.0]})
    with pytest.raises(ValueError, match="unique keys"):
        frame.custom.compare_rows(frame, "id", columns="x")


def test_profile_data_matches_pandas():
    rng = np.random.default_rng(5)
    n = 20_000
    f = rng.normal(size=n)
    f[::7], f[::11], f[::13], f[::17] = np.nan, np.inf, -0.0, 0.0
    cols = {"f64": f, "f32": f.astype(np.float32), "i64": rng.integers(-2 ** 62, 2 ** 62, n),
            "i64s": rng.integers(-5, 5, n), "i32": rng.integers(-10 ** 9, 10 ** 9, n).astype(np.int32),
            "u8": rng.integers(0, 256, n).astype(np.uint8), "b": rng.random(n) < 0.5,
            "s": np.asarray([f"v{i % 97}" for i in range(n)]), "const": np.zeros(n, dtype=np.int64)}
    profile = okl.DataFrame(cols).custom.profile_data()
    for name, values in cols.items():
        info = profile[name] if name in profile else profile["columns"][name]
        series = pd.Series(values)
        present = series.dropna()
        distinct = present.replace(-0.0, 0.0).nunique() if values.dtype.kind == "f" else present.nunique()
        assert info["distinct_count"] == distinct, name
        assert info["missing_count"] == int(series.isna().sum()), name
        if values.dtype.kind in "iuf":
            finite = present[np.isfinite(present)]
            assert info["min"] == finite.min() and info["max"] == finite.max(), name


def test_parse_numeric_report_matches_generic_comparison(monkeypatch):
    from openkl.analytics.custom import cleaning
    text = Series(np.asarray([" 1,234.5", "bad", "", "7", "1e3", "  -2 ", "１２"], dtype=str))
    text = Series(_openkl.set_null_mask(text._col, Series(np.array([0, 0, 1, 0, 0, 0, 0], dtype=bool))._col))
    frame = okl.DataFrame({"t": text})
    fast = frame.custom.parse_numeric("t", thousands=",")
    original = _utils.transformed
    with monkeypatch.context() as patch:
        patch.setattr(cleaning, "transformed",
                      lambda f, r, p=None, *, owned=False, precomputed_changes=None: original(f, r, p, owned=owned))
        slow = frame.custom.parse_numeric("t", thousands=",")
    assert _frame_equal(fast["data"], slow["data"])
    assert encode(fast["changes"]) == encode(slow["changes"])
    assert encode(fast["failures"]) == encode(slow["failures"])


# --------------------------------------------------------------------------
# read_csv: typed, exact, quote-aware, parallel
# --------------------------------------------------------------------------

def _read_both(tmp_path, name, text, **kwargs):
    path = tmp_path / name
    path.write_text(text, newline="")
    return okl.read_csv(str(path), **kwargs), path


def test_read_csv_infers_exact_types(tmp_path):
    frame, _ = _read_both(tmp_path, "types.csv",
                          "id,price,name\n123456789,19.99,apple\n9007199254740993,0.1,banana\n")
    assert str(frame["id"].dtype).endswith("Int64")
    assert frame["id"].to_list() == [123456789, 9007199254740993]
    assert str(frame["price"].dtype).endswith("Float64")
    assert frame["price"].to_list() == [19.99, 0.1]
    assert frame["name"].to_list() == ["apple", "banana"]


def test_read_csv_missing_values_follow_pandas(tmp_path):
    frame, path = _read_both(tmp_path, "missing.csv", "a,b,c\n1,,x\n2,3.5,\n,4,z\n")
    expected = pd.read_csv(path)
    np.testing.assert_array_equal(frame["a"].to_numpy(), expected["a"].to_numpy())  # int + missing -> float NaN
    np.testing.assert_array_equal(frame["b"].to_numpy(), expected["b"].to_numpy())
    nulls = np.asarray(frame["c"].is_null().to_numpy(), dtype=bool)
    assert nulls.tolist() == [False, True, False]


@pytest.mark.parametrize("name,text", [
    ("quotes.csv", 'a,b\n"hello, world",1\n"say ""hi""",2\n"multi\nline",3\n'),
    ("crlf.csv", "a,b\r\n1,2\r\n\r\n3,4\r\n"),
    ("short.csv", "a,b,c\n1,2,3\n4,5\n"),
    ("late_text.csv", "a\n" + "1\n" * 10 + "oops\n"),
    ("no_eol.csv", "a,b\n1,2"),
    ("scientific.csv", "a\n1e3\n-2.5E-3\n+7\n"),
])
def test_read_csv_matches_pandas(tmp_path, name, text):
    frame, path = _read_both(tmp_path, name, text)
    expected = pd.read_csv(path, keep_default_na=False, na_values=[""])
    assert frame.columns == list(expected.columns)
    for column in expected.columns:
        got, want = frame[column], expected[column]
        if want.dtype.kind in "iuf":
            np.testing.assert_array_equal(got.to_numpy().astype(float), want.to_numpy().astype(float))
        else:
            assert got.to_list() == want.tolist()


def test_read_csv_projection_keeps_request_order(tmp_path):
    frame, _ = _read_both(tmp_path, "proj.csv", "a,b,c\n1,x,2.5\n3,y,4.5\n", columns=["c", "a"])
    assert frame.columns == ["c", "a"]
    assert frame["c"].to_list() == [2.5, 4.5]


def test_read_csv_parallel_chunks_are_exact(tmp_path):
    rng = np.random.default_rng(0)
    n = 300_000  # large enough to be split across threads
    text = np.where(rng.random(n) < 0.01, 'say "hi"\nnext', "plain")
    source = pd.DataFrame({"i": rng.integers(-2 ** 62, 2 ** 62, n), "f": rng.normal(size=n), "s": text})
    path = tmp_path / "big.csv"
    source.to_csv(path, index=False)
    frame = okl.read_csv(str(path))
    assert frame["i"].to_list() == source["i"].tolist()
    # Bit-exact parsing: the written repr round-trips exactly (pandas' default parser does not).
    np.testing.assert_array_equal(frame["f"].to_numpy().view(np.uint64), source["f"].to_numpy().view(np.uint64))
    assert frame["s"].to_list() == source["s"].tolist()


# --------------------------------------------------------------------------
# Groupby skips missing values, as in pandas
# --------------------------------------------------------------------------

def test_groupby_aggregates_skip_missing_like_pandas():
    rng = np.random.default_rng(6)
    n = 300_000  # large enough for the parallel accumulation path
    keys = rng.integers(0, 50, n)
    values = rng.normal(size=n)
    values[rng.random(n) < 0.2] = np.nan
    values[keys == 7] = np.nan  # a group with no present values
    raw_ints = rng.integers(-100, 100, n)
    int_mask = rng.random(n) < 0.1
    ints = Series(_openkl.set_null_mask(Series(raw_ints)._col, Series(int_mask)._col))
    frame = okl.DataFrame({"k": keys, "v": values})
    frame["i"] = ints
    reference = pd.DataFrame({"k": keys, "v": values,
                              "i": pd.array(np.where(int_mask, pd.NA, raw_ints), dtype="Int64")})
    ops = ["sum", "mean", "min", "max", "count", "std"]
    for column in ("v", "i"):
        got = frame.groupby("k").agg({column: ops}).sort_values("k")
        expected = reference.groupby("k")[column].agg(ops).astype("float64")
        for op in ops:
            np.testing.assert_allclose(got[f"{column}_{op}"].to_numpy().astype(float), expected[op].to_numpy(),
                                       rtol=1e-9, equal_nan=True, err_msg=f"{column}_{op}")


def test_groupby_on_csv_with_missing_values(tmp_path):
    path = tmp_path / "orders.csv"
    path.write_text("customer,amount\na,10\nb,\nb,5\nc,\n")
    result = okl.read_csv(str(path)).groupby("customer").agg({"amount": ["sum", "mean", "count"]})
    result = result.sort_values("customer")
    assert result["amount_sum"].to_list() == [10.0, 5.0, 0.0]
    assert result["amount_count"].to_list() == [1, 1, 0]
    means = result["amount_mean"].to_list()
    assert means[:2] == [10.0, 5.0] and math.isnan(means[2])
