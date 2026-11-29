import pytest
import numpy as np
import openkl as okl
from openkl import DataFrame, Series
from openkl.resample import parse_duration_to_nanos

def test_duration_parsing():
    """Verify string frequency parsing to nanoseconds."""
    assert parse_duration_to_nanos("1s") == 1_000_000_000
    assert parse_duration_to_nanos("30s") == 30 * 1_000_000_000
    assert parse_duration_to_nanos("5min") == 5 * 60 * 1_000_000_000
    assert parse_duration_to_nanos("1h") == 3600 * 1_000_000_000
    assert parse_duration_to_nanos("1D") == 86400 * 1_000_000_000
    assert parse_duration_to_nanos("1w") == 7 * 86400 * 1_000_000_000

def test_forward_and_backward_fill():
    """Verify hardware-accelerated ffill and bfill on Series and DataFrame."""
    vals = [10.0, float("nan"), float("nan"), 40.0, float("nan"), 60.0]
    s = Series(vals, name="v")

    # Unlimited ffill
    sf = s.ffill()
    np.testing.assert_allclose(sf.to_numpy(), [10.0, 10.0, 10.0, 40.0, 40.0, 60.0])

    # Limited ffill (limit=1)
    sf_lim = s.ffill(limit=1)
    np_lim = sf_lim.to_numpy()
    assert np_lim[0] == 10.0
    assert np_lim[1] == 10.0
    assert np.isnan(np_lim[2])
    assert np_lim[3] == 40.0
    assert np_lim[4] == 40.0
    assert np_lim[5] == 60.0

    # Unlimited bfill
    sb = s.bfill()
    np.testing.assert_allclose(sb.to_numpy(), [10.0, 40.0, 40.0, 40.0, 60.0, 60.0])

    # DataFrame ffill and bfill
    df = DataFrame({"a": vals, "b": [float("nan"), 1.0, 2.0, float("nan"), 4.0, 5.0]})
    df_f = df.ffill()
    np.testing.assert_allclose(df_f["a"].to_numpy(), [10.0, 10.0, 10.0, 40.0, 40.0, 60.0])
    assert np.isnan(df_f["b"].to_numpy()[0])
    assert df_f["b"].to_numpy()[3] == 2.0

def test_linear_interpolation():
    """Verify linear interpolation across missing values."""
    s = Series([0.0, float("nan"), float("nan"), 30.0, 40.0], name="v")
    s_interp = s.interpolate(method="linear")
    np.testing.assert_allclose(s_interp.to_numpy(), [0.0, 10.0, 20.0, 30.0, 40.0])

    # DataFrame interpolation
    df = DataFrame({
        "v": [0.0, float("nan"), float("nan"), 30.0, 40.0],
        "cat": ["a", "b", "c", "d", "e"]
    })
    df_interp = df.interpolate()
    np.testing.assert_allclose(df_interp["v"].to_numpy(), [0.0, 10.0, 20.0, 30.0, 40.0])
    assert list(df_interp["cat"]) == ["a", "b", "c", "d", "e"]

def test_vectorized_deltas():
    """Verify diff and pct_change calculations."""
    s = Series([100.0, 110.0, 121.0, 121.0], name="p")
    sd = s.diff(periods=1)
    sp = s.pct_change(periods=1)

    assert np.isnan(sd.to_numpy()[0])
    assert sd.to_numpy()[1] == 10.0
    assert sd.to_numpy()[2] == 11.0
    assert sd.to_numpy()[3] == 0.0

    assert np.isnan(sp.to_numpy()[0])
    np.testing.assert_allclose(sp.to_numpy()[1], 0.10, rtol=1e-5)
    np.testing.assert_allclose(sp.to_numpy()[2], 0.10, rtol=1e-5)
    np.testing.assert_allclose(sp.to_numpy()[3], 0.0, rtol=1e-5)

def test_dynamic_resample_ohlc():
    """Verify OHLC financial resampling and multi-column aggregation."""
    # 6 ticks spanning 2 minutes
    s_to_ns = 1_000_000_000
    timestamps = [
        10 * s_to_ns, 25 * s_to_ns, 50 * s_to_ns, # Min 0
        70 * s_to_ns, 85 * s_to_ns, 110 * s_to_ns # Min 1
    ]
    prices = [100.0, 105.0, 98.0, 99.0, 112.0, 108.0]
    volumes = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]

    df = DataFrame({
        "timestamp": timestamps,
        "price": prices,
        "volume": volumes
    })

    # Resample OHLC
    ohlc = df.resample("1min", on="timestamp").ohlc("price")
    assert len(ohlc) == 2
    assert "open" in ohlc.columns and "high" in ohlc.columns and "low" in ohlc.columns and "close" in ohlc.columns
    np.testing.assert_allclose(ohlc["open"].to_numpy(), [100.0, 99.0])
    np.testing.assert_allclose(ohlc["high"].to_numpy(), [105.0, 112.0])
    np.testing.assert_allclose(ohlc["low"].to_numpy(), [98.0, 99.0])
    np.testing.assert_allclose(ohlc["close"].to_numpy(), [98.0, 108.0])

    # Multi-aggregation spec
    agg_df = df.resample("1min", on="timestamp").agg({
        "price": ["open", "high", "low", "close"],
        "volume": "sum"
    })
    assert len(agg_df) == 2
    assert "price_open" in agg_df.columns
    assert "price_high" in agg_df.columns
    assert "volume_sum" in agg_df.columns
    np.testing.assert_allclose(agg_df["volume_sum"].to_numpy(), [60.0, 150.0])

def test_resample_reductions_and_imputation():
    """Verify mean, sum, min, max, count and ffill on Resampler."""
    s_to_ns = 1_000_000_000
    timestamps = [0, 10 * s_to_ns, 65 * s_to_ns]
    values = [10.0, 20.0, 50.0]

    df = DataFrame({"timestamp": timestamps, "v": values})
    r = df.resample("1min", on="timestamp")

    r_mean = r.mean()
    assert len(r_mean) == 2
    np.testing.assert_allclose(r_mean["v"].to_numpy(), [15.0, 50.0])

    r_sum = r.sum()
    np.testing.assert_allclose(r_sum["v"].to_numpy(), [30.0, 50.0])

    r_count = r.count()
    np.testing.assert_allclose(r_count["v"].to_numpy(), [2.0, 1.0])

    # Resampler imputation
    r_ffill = r.ffill()
    assert len(r_ffill) == 2
    np.testing.assert_allclose(r_ffill["v"].to_numpy(), [10.0, 50.0])

def test_rolling_time_windows():
    """Verify duration-based rolling window calculation."""
    s_to_ns = 1_000_000_000
    ts = [0, 10 * s_to_ns, 20 * s_to_ns, 40 * s_to_ns, 50 * s_to_ns]
    prices = [1.0, 2.0, 3.0, 4.0, 5.0]

    df = DataFrame({"timestamp": ts, "price": prices})

    # Rolling 25s window:
    # 0s: [0s] -> 1.0
    # 10s: [0s, 10s] -> 1.5
    # 20s: [0s, 10s, 20s] -> 2.0
    # 40s: [20s, 40s] -> 3.5
    # 50s: [40s, 50s] -> 4.5
    r25 = df.rolling(window="25s", on="timestamp")
    rm = r25.mean()
    np.testing.assert_allclose(rm["price"].to_numpy(), [1.0, 1.5, 2.0, 3.5, 4.5])

    rsum = r25.sum()
    np.testing.assert_allclose(rsum["price"].to_numpy(), [1.0, 3.0, 6.0, 7.0, 9.0])

    rmin = r25.min()
    np.testing.assert_allclose(rmin["price"].to_numpy(), [1.0, 1.0, 1.0, 3.0, 4.0])

    rmax = r25.max()
    np.testing.assert_allclose(rmax["price"].to_numpy(), [1.0, 2.0, 3.0, 4.0, 5.0])

    rcnt = r25.count()
    np.testing.assert_allclose(rcnt["price"].to_numpy(), [1.0, 2.0, 3.0, 2.0, 2.0])

    # Series rolling time window
    s_rm = df["price"].rolling(window="25s", on=df["timestamp"]).mean()
    np.testing.assert_allclose(s_rm.to_numpy(), [1.0, 1.5, 2.0, 3.5, 4.5])
