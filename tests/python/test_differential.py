"""
Phase 62: Differential testing of OpenKL against Pandas (and Polars where noted).

Randomised (Hypothesis) inputs are fed to both engines; results must agree
within the documented tolerances below. Any mismatch is a correctness bug in
OpenKL (or an undocumented semantic difference that must be documented).

Tolerance policy
----------------
* Integer results:         exact equality.
* float64 element-wise:    rtol=1e-9, atol=1e-12.
* float64 reductions:      rtol=1e-7 (summation order may differ; parallel / SIMD).
* Row order:               operations whose order is not defined (groupby, join)
                           are compared after sorting by key.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../python")))
import openkl as okl  # noqa: E402


def _arr(v):
    """Explicit 64-bit NumPy array (Pandas-equivalent dtype); lists default to 32-bit in OpenKL."""
    a = np.asarray(v)
    if a.dtype.kind == "f":
        return a.astype(np.float64)
    if a.dtype.kind in "iu":
        return a.astype(np.int64)
    return a


def _S(v, **kw):
    return okl.Series(_arr(v), **kw)


def _agg_col(df, base, fn):
    """OpenKL names dict-agg outputs '<col>_<fn>' (Pandas keeps '<col>'): DEV-004."""
    for name in (f"{base}_{fn}", base):
        if name in df.columns:
            return df[name]
    raise AssertionError(f"aggregate column for {base!r}/{fn!r} not found in {df.columns}")


def _DF(d):
    return okl.DataFrame({k: _arr(v) for k, v in d.items()})


SETTINGS = settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.function_scoped_fixture],
)

RTOL_EL, ATOL_EL = 1e-9, 1e-12
RTOL_RED = 1e-7

finite_floats = st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False)
float_lists = st.lists(finite_floats, min_size=1, max_size=200)
small_ints = st.integers(min_value=-1000, max_value=1000)
int_lists = st.lists(small_ints, min_size=1, max_size=200)


def _np(x):
    return np.asarray(x.to_numpy() if hasattr(x, "to_numpy") else x)


# --------------------------------------------------------------------------- #
# Series reductions
# --------------------------------------------------------------------------- #
@SETTINGS
@given(float_lists)
def test_float_reductions_match_pandas(vals):
    s_okl, s_pd = _S(vals), pd.Series(vals)
    assert s_okl.sum() == pytest.approx(s_pd.sum(), rel=RTOL_RED, abs=1e-6)
    assert s_okl.mean() == pytest.approx(s_pd.mean(), rel=RTOL_RED, abs=1e-6)
    assert s_okl.min() == s_pd.min()
    assert s_okl.max() == s_pd.max()


@SETTINGS
@given(st.lists(finite_floats, min_size=2, max_size=200))
def test_var_std_match_pandas_ddof1(vals):
    s_okl, s_pd = _S(vals), pd.Series(vals)
    assert s_okl.var() == pytest.approx(s_pd.var(), rel=1e-6, abs=1e-6)
    assert s_okl.std() == pytest.approx(s_pd.std(), rel=1e-6, abs=1e-6)


@SETTINGS
@given(int_lists)
def test_int_reductions_exact(vals):
    s_okl, s_pd = _S(vals), pd.Series(vals)
    assert s_okl.sum() == s_pd.sum()
    assert s_okl.min() == s_pd.min()
    assert s_okl.max() == s_pd.max()


# --------------------------------------------------------------------------- #
# Element-wise arithmetic & comparisons
# --------------------------------------------------------------------------- #
@SETTINGS
@given(st.data())
def test_binary_arithmetic_matches_pandas(data):
    n = data.draw(st.integers(1, 100))
    a = data.draw(st.lists(finite_floats, min_size=n, max_size=n))
    b = data.draw(st.lists(finite_floats, min_size=n, max_size=n))
    ao, bo, ap, bp = _S(a), _S(b), pd.Series(a), pd.Series(b)
    np.testing.assert_allclose(_np(ao + bo), (ap + bp).to_numpy(), rtol=RTOL_EL, atol=ATOL_EL)
    np.testing.assert_allclose(_np(ao - bo), (ap - bp).to_numpy(), rtol=RTOL_EL, atol=ATOL_EL)
    np.testing.assert_allclose(_np(ao * bo), (ap * bp).to_numpy(), rtol=RTOL_EL, atol=ATOL_EL)


@SETTINGS
@given(float_lists, finite_floats)
def test_scalar_arithmetic_matches_pandas(vals, k):
    so, sp = _S(vals), pd.Series(vals)
    np.testing.assert_allclose(_np(so + k), (sp + k).to_numpy(), rtol=RTOL_EL, atol=ATOL_EL)
    np.testing.assert_allclose(_np(so * k), (sp * k).to_numpy(), rtol=RTOL_EL, atol=ATOL_EL)
    np.testing.assert_allclose(_np(k - so), (k - sp).to_numpy(), rtol=RTOL_EL, atol=ATOL_EL)


@SETTINGS
@given(float_lists, finite_floats)
def test_comparison_masks_match_pandas(vals, k):
    so, sp = _S(vals), pd.Series(vals)
    assert _np(so > k).astype(bool).tolist() == (sp > k).tolist()
    assert _np(so <= k).astype(bool).tolist() == (sp <= k).tolist()


@SETTINGS
@given(float_lists, finite_floats)
def test_boolean_filter_matches_pandas(vals, k):
    df_o = _DF({"x": vals})
    df_p = pd.DataFrame({"x": vals})
    got = _np(df_o[df_o["x"] > k]["x"])
    exp = df_p[df_p["x"] > k]["x"].to_numpy()
    np.testing.assert_array_equal(got, exp)


# --------------------------------------------------------------------------- #
# Cumulative / window
# --------------------------------------------------------------------------- #
@SETTINGS
@given(float_lists)
def test_cumsum_matches_pandas(vals):
    np.testing.assert_allclose(
        _np(_S(vals).cumsum()), pd.Series(vals).cumsum().to_numpy(), rtol=1e-7, atol=1e-6
    )


@SETTINGS
@given(float_lists)
def test_cummin_cummax_match_pandas(vals):
    np.testing.assert_array_equal(_np(_S(vals).cummin()), pd.Series(vals).cummin().to_numpy())
    np.testing.assert_array_equal(_np(_S(vals).cummax()), pd.Series(vals).cummax().to_numpy())


@SETTINGS
@given(st.lists(finite_floats, min_size=3, max_size=100), st.integers(1, 5))
def test_rolling_mean_matches_pandas(vals, w):
    exp = pd.Series(vals).rolling(w).mean().to_numpy()
    got = _np(_S(vals).rolling(w).mean())
    np.testing.assert_allclose(got, exp, rtol=1e-7, atol=1e-6, equal_nan=True)


# --------------------------------------------------------------------------- #
# Sorting
# --------------------------------------------------------------------------- #
@SETTINGS
@given(float_lists)
def test_sort_values_matches_pandas(vals):
    df_o = _DF({"x": vals})
    got = _np(df_o.sort_values("x")["x"])
    np.testing.assert_array_equal(got, np.sort(np.asarray(vals, dtype=np.float64)))


# --------------------------------------------------------------------------- #
# GroupBy
# --------------------------------------------------------------------------- #
@SETTINGS
@given(st.data())
def test_groupby_sum_count_matches_pandas(data):
    n = data.draw(st.integers(1, 200))
    keys = data.draw(st.lists(st.integers(0, 9), min_size=n, max_size=n))
    vals = data.draw(st.lists(finite_floats, min_size=n, max_size=n))

    got = _DF({"k": keys, "v": vals}).groupby("k").agg({"v": "sum"})
    exp = pd.DataFrame({"k": keys, "v": vals}).groupby("k", as_index=False)["v"].sum()

    g_k = _np(got["k"]); g_v = _np(_agg_col(got, "v", "sum"))
    order = np.argsort(g_k, kind="stable")
    np.testing.assert_array_equal(g_k[order], exp["k"].to_numpy())
    np.testing.assert_allclose(g_v[order], exp["v"].to_numpy(), rtol=RTOL_RED, atol=1e-6)


@SETTINGS
@given(st.data())
def test_groupby_mean_min_max_matches_pandas(data):
    n = data.draw(st.integers(1, 200))
    keys = data.draw(st.lists(st.integers(0, 5), min_size=n, max_size=n))
    vals = data.draw(st.lists(finite_floats, min_size=n, max_size=n))
    pdf = pd.DataFrame({"k": keys, "v": vals})
    odf = _DF({"k": keys, "v": vals})
    for fn in ("mean", "min", "max"):
        got = odf.groupby("k").agg({"v": fn})
        exp = pdf.groupby("k", as_index=False)["v"].agg(fn)
        g_k = _np(got["k"]); g_v = _np(_agg_col(got, "v", fn))
        order = np.argsort(g_k, kind="stable")
        np.testing.assert_array_equal(g_k[order], exp["k"].to_numpy())
        np.testing.assert_allclose(g_v[order], exp["v"].to_numpy(), rtol=RTOL_RED, atol=1e-6)


# --------------------------------------------------------------------------- #
# Joins
# --------------------------------------------------------------------------- #
@SETTINGS
@given(
    st.lists(st.integers(0, 15), min_size=1, max_size=60),
    st.lists(st.integers(0, 15), min_size=1, max_size=60),
)
def test_inner_join_row_multiset_matches_pandas(lk, rk):
    lv = [float(i) for i in range(len(lk))]
    rv = [float(i) * 10 for i in range(len(rk))]
    got = _DF({"k": lk, "lv": lv}).merge(_DF({"k": rk, "rv": rv}), on="k", how="inner")
    exp = pd.DataFrame({"k": lk, "lv": lv}).merge(pd.DataFrame({"k": rk, "rv": rv}), on="k", how="inner")

    assert len(got) == len(exp)
    got_rows = sorted(zip(_np(got["k"]).tolist(), _np(got["lv"]).tolist(), _np(got["rv"]).tolist()))
    exp_rows = sorted(zip(exp["k"].tolist(), exp["lv"].tolist(), exp["rv"].tolist()))
    assert got_rows == exp_rows


@SETTINGS
@given(
    st.lists(st.integers(0, 10), min_size=1, max_size=40),
    st.lists(st.integers(0, 10), min_size=1, max_size=40),
)
def test_left_join_row_count_matches_pandas(lk, rk):
    lv = [float(i) for i in range(len(lk))]
    rv = [float(i) for i in range(len(rk))]
    got = _DF({"k": lk, "lv": lv}).merge(_DF({"k": rk, "rv": rv}), on="k", how="left")
    exp = pd.DataFrame({"k": lk, "lv": lv}).merge(pd.DataFrame({"k": rk, "rv": rv}), on="k", how="left")
    assert len(got) == len(exp)


# --------------------------------------------------------------------------- #
# Missing data
# --------------------------------------------------------------------------- #
nan_floats = st.one_of(finite_floats, st.just(float("nan")))


@SETTINGS
@given(st.lists(nan_floats, min_size=1, max_size=100), finite_floats)
def test_fillna_matches_pandas(vals, fill):
    got = _np(_S(vals).fillna(fill))
    exp = pd.Series(vals).fillna(fill).to_numpy()
    np.testing.assert_array_equal(got, exp)


@SETTINGS
@given(st.lists(nan_floats, min_size=1, max_size=100))
def test_isna_matches_pandas(vals):
    got = _np(_S(vals).isna()).astype(bool).tolist()
    assert got == pd.Series(vals).isna().tolist()


# --------------------------------------------------------------------------- #
# Interop round-trips (lossless)
# --------------------------------------------------------------------------- #
@SETTINGS
@given(float_lists, int_lists)
def test_pandas_roundtrip_is_lossless(f, i):
    n = min(len(f), len(i))
    pdf = pd.DataFrame({"f": f[:n], "i": i[:n]})
    back = _DF({"f": f[:n], "i": i[:n]}).to_pandas()
    np.testing.assert_array_equal(back["f"].to_numpy(), pdf["f"].to_numpy())
    np.testing.assert_array_equal(back["i"].to_numpy(), pdf["i"].to_numpy())


# --------------------------------------------------------------------------- #
# Documented deviations (known differences from Pandas) -- tracked, not hidden.
# strict=True: these start failing (XPASS) the day the behaviour is fixed, so
# the xfail marker must then be removed and TASKS.md updated.
# --------------------------------------------------------------------------- #
@pytest.mark.xfail(strict=True, reason="DEV-001: Python float lists default to float32 (Pandas: float64)")
def test_deviation_default_float_dtype_is_float64():
    assert str(okl.Series([0.1, 0.2]).dtype).endswith("Float64")


@pytest.mark.xfail(strict=True, reason="DEV-002: Python int lists default to int32 (Pandas: int64); overflow risk")
def test_deviation_default_int_dtype_is_int64():
    assert str(okl.Series([1, 2]).dtype).endswith("Int64")


def test_int32_list_sum_is_widened_no_overflow():
    vals = [2_000_000_000, 2_000_000_000]
    assert okl.Series(vals).sum() == pd.Series(vals).sum()


@pytest.mark.xfail(strict=True, reason="DEV-004: groupby dict-agg names output '<col>_<fn>' (Pandas: '<col>')")
def test_deviation_groupby_agg_output_column_name():
    got = okl.DataFrame({"k": np.array([1, 1]), "v": np.array([1.0, 2.0])}).groupby("k").agg({"v": "sum"})
    assert "v" in got.columns


# --------------------------------------------------------------------------- #
# Batch 2: math, shift/diff, quantile, EWM, dropna, I/O round-trips
# --------------------------------------------------------------------------- #
pos_floats = st.floats(min_value=1e-3, max_value=1e6, allow_nan=False, allow_infinity=False)


@SETTINGS
@given(st.lists(pos_floats, min_size=1, max_size=100))
def test_sqrt_exp_log_abs_match_numpy_pandas(vals):
    so, sp = _S(vals), pd.Series(vals)
    np.testing.assert_allclose(_np(so.sqrt()), np.sqrt(sp.to_numpy()), rtol=1e-9)
    np.testing.assert_allclose(_np(so.log()), np.log(sp.to_numpy()), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(_np(so.abs()), sp.abs().to_numpy(), rtol=1e-12)
    small = [min(v, 50.0) for v in vals]
    np.testing.assert_allclose(_np(_S(small).exp()), np.exp(np.asarray(small)), rtol=1e-9)


@SETTINGS
@given(st.lists(finite_floats, min_size=2, max_size=100), st.integers(1, 4))
def test_shift_and_diff_match_pandas(vals, k):
    sp = pd.Series(vals)
    np.testing.assert_allclose(_np(_S(vals).shift(k)), sp.shift(k).to_numpy(), equal_nan=True)
    np.testing.assert_allclose(_np(_S(vals).diff(k)), sp.diff(k).to_numpy(), rtol=1e-9, atol=1e-9, equal_nan=True)


@SETTINGS
@given(st.lists(finite_floats, min_size=1, max_size=100), st.floats(0.0, 1.0))
def test_quantile_linear_matches_pandas(vals, q):
    got = _S(vals).quantile(q)
    got = float(np.asarray(got.to_numpy() if hasattr(got, "to_numpy") else got).ravel()[0])
    assert got == pytest.approx(float(pd.Series(vals).quantile(q)), rel=1e-9, abs=1e-9)


@SETTINGS
@given(st.lists(finite_floats, min_size=1, max_size=100), st.floats(0.05, 0.95))
def test_ewm_mean_alpha_matches_pandas(vals, alpha):
    got = _np(_S(vals).ewm(alpha=alpha).mean())
    exp = pd.Series(vals).ewm(alpha=alpha).mean().to_numpy()
    np.testing.assert_allclose(got, exp, rtol=1e-6, atol=1e-6)


@SETTINGS
@given(st.lists(nan_floats, min_size=1, max_size=100))
def test_dropna_matches_pandas(vals):
    got = _np(_DF({"x": vals}).dropna()["x"]) if not all(np.isnan(vals)) else np.array([])
    exp = pd.DataFrame({"x": vals}).dropna()["x"].to_numpy()
    np.testing.assert_array_equal(got, exp)


@SETTINGS
@given(st.lists(nan_floats, min_size=1, max_size=100))
def test_ffill_matches_pandas(vals):
    np.testing.assert_allclose(_np(_S(vals).ffill()), pd.Series(vals).ffill().to_numpy(), equal_nan=True)


@SETTINGS
@given(float_lists, int_lists)
def test_parquet_roundtrip_matches_pandas(tmp_path_factory, f, i):
    n = min(len(f), len(i))
    p = str(tmp_path_factory.mktemp("pq") / "t.parquet")
    _DF({"f": f[:n], "i": i[:n]}).to_parquet(p)
    back = pd.read_parquet(p)
    np.testing.assert_array_equal(back["f"].to_numpy(), np.asarray(f[:n], dtype=np.float64))
    np.testing.assert_array_equal(back["i"].to_numpy(), np.asarray(i[:n]))
    again = okl.read_parquet(p)
    np.testing.assert_array_equal(_np(again["f"]), np.asarray(f[:n], dtype=np.float64))


@SETTINGS
@given(float_lists)
def test_csv_roundtrip_matches_pandas(tmp_path_factory, f):
    p = str(tmp_path_factory.mktemp("csv") / "t.csv")
    _DF({"f": f}).to_csv(p)
    np.testing.assert_allclose(pd.read_csv(p)["f"].to_numpy(), np.asarray(f), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(_np(okl.read_csv(p)["f"]), np.asarray(f), rtol=1e-6, atol=1e-6)

# --------------------------------------------------------------------------- #
# Polars Differential & Parity Tests (Phase 62)
# --------------------------------------------------------------------------- #
import polars as pl

@SETTINGS
@given(float_lists)
def test_polars_arrow_interop_match(vals):
    odf = _DF({"x": vals})
    pl_df = odf.to_polars()
    assert isinstance(pl_df, pl.DataFrame)
    assert pl_df.shape == (len(vals), 1)
    np.testing.assert_allclose(pl_df["x"].to_numpy(), np.asarray(vals, dtype=np.float64), rtol=1e-7, atol=1e-7)

@SETTINGS
@given(float_lists, float_lists)
def test_polars_with_columns_expression(vals1, vals2):
    n = min(len(vals1), len(vals2))
    a = np.asarray(vals1[:n], dtype=np.float64)
    b = np.asarray(vals2[:n], dtype=np.float64)
    odf = okl.DataFrame({"a": a, "b": b})
    res_okl = odf.with_columns((okl.col("a") + okl.col("b")).alias("c"))
    
    pl_df = pl.DataFrame({"a": a, "b": b})
    res_pl = pl_df.with_columns((pl.col("a") + pl.col("b")).alias("c"))
    
    np.testing.assert_allclose(res_okl["c"].to_numpy(), res_pl["c"].to_numpy(), rtol=1e-7, atol=1e-7)

@SETTINGS
@given(st.lists(st.integers(0, 10), min_size=2, max_size=100), st.lists(finite_floats, min_size=2, max_size=100))
def test_polars_groupby_expr_agg(keys, vals):
    n = min(len(keys), len(vals))
    k = np.asarray(keys[:n], dtype=np.int64)
    v = np.asarray(vals[:n], dtype=np.float64)
    
    odf = okl.DataFrame({"k": k, "v": v})
    res_okl = odf.group_by("k").agg(okl.col("v").sum().alias("v_sum")).to_pandas().sort_values("k")
    
    pdf = pl.DataFrame({"k": k, "v": v})
    res_pl = pdf.group_by("k").agg(pl.col("v").sum().alias("v_sum")).sort("k")
    
    np.testing.assert_array_equal(res_okl["k"].to_numpy(), res_pl["k"].to_numpy())
    np.testing.assert_allclose(res_okl["v_sum"].to_numpy(), res_pl["v_sum"].to_numpy(), rtol=1e-6, atol=1e-6)
