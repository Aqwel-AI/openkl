import pytest
import datetime
import numpy as np
import openkl as okl
from openkl.temporal import parse_duration_to_nanos, to_datetime, DatetimeProperties

def test_parse_duration_to_nanos():
    assert parse_duration_to_nanos(1000) == 1000
    assert parse_duration_to_nanos(datetime.timedelta(seconds=1)) == 1_000_000_000
    assert parse_duration_to_nanos("500ns") == 500
    assert parse_duration_to_nanos("10us") == 10_000
    assert parse_duration_to_nanos("2ms") == 2_000_000
    assert parse_duration_to_nanos("1s") == 1_000_000_000
    assert parse_duration_to_nanos("2m") == 120_000_000_000
    assert parse_duration_to_nanos("1h") == 3600 * 1_000_000_000
    assert parse_duration_to_nanos("1d") == 86400 * 1_000_000_000
    assert parse_duration_to_nanos("1w") == 7 * 86400 * 1_000_000_000
    
    with pytest.raises(ValueError):
        _ = parse_duration_to_nanos("invalid_freq")

def test_to_datetime_and_dt_accessors():
    dates = ["2026-01-01T12:00:00Z", "2026-06-15T08:30:45Z"]
    s_dt = to_datetime(dates)
    
    assert s_dt.dt.year.to_numpy()[0] == 2026
    assert s_dt.dt.month.to_numpy()[0] == 1
    assert s_dt.dt.month.to_numpy()[1] == 6
    assert s_dt.dt.day.to_numpy()[0] == 1
    assert s_dt.dt.day.to_numpy()[1] == 15
    assert s_dt.dt.hour.to_numpy()[0] == 12
    assert s_dt.dt.minute.to_numpy()[1] == 30
    assert s_dt.dt.second.to_numpy()[1] == 45
    
    # Floor, Ceil, Round
    floored = s_dt.dt.floor("1d")
    assert len(floored) == 2
    ceiled = s_dt.dt.ceil("1d")
    assert len(ceiled) == 2
    rounded = s_dt.dt.round("1h")
    assert len(rounded) == 2
    
    # Python datetime conversion
    pydts = s_dt.dt.to_pydatetime()
    assert len(pydts) == 2
    assert isinstance(pydts[0], datetime.datetime)

def test_to_datetime_various_types():
    # Numpy array datetime64
    arr = np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[ns]")
    s1 = to_datetime(arr)
    assert len(s1) == 2
    
    # Integer array
    arr_int = np.array([1700000000, 1700000010], dtype=np.int64)
    s2 = to_datetime(arr_int, unit="s")
    assert len(s2) == 2
    
    # Single string
    s3 = to_datetime("2026-05-01T00:00:00Z")
    assert len(s3) == 1

def test_resampler():
    dates = ["2026-01-01T00:00:00Z", "2026-01-01T00:01:00Z", "2026-01-01T01:00:00Z"]
    df = okl.DataFrame({
        "time": to_datetime(dates),
        "val": np.array([10.0, 20.0, 50.0])
    })
    res = df.resample("1h", on="time").sum()
    assert len(res) == 2
