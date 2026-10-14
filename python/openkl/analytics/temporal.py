import re
import datetime
from typing import Union, List, Optional, Any, Dict
import numpy as np

from .. import _openkl

def parse_duration_to_nanos(freq: Union[str, int, float, datetime.timedelta]) -> int:
    """Parse a frequency / duration specification into integer nanoseconds."""
    if isinstance(freq, (int, float)):
        return int(freq)
    if isinstance(freq, datetime.timedelta):
        return int(freq.total_seconds() * 1e9)

    s = str(freq).strip()
    match = re.match(r"^(\d+)?\s*([a-zA-Zµ]+)$", s)
    if not match:
        raise ValueError(f"Cannot parse frequency string: '{freq}'")

    count_str, unit = match.groups()
    count = int(count_str) if count_str else 1
    u = unit.lower()

    if u in ("ns", "nanosecond", "nanoseconds"):
        multiplier = 1
    elif u in ("us", "µs", "microsecond", "microseconds"):
        multiplier = 1_000
    elif u in ("ms", "millisecond", "milliseconds"):
        multiplier = 1_000_000
    elif u in ("s", "sec", "second", "seconds"):
        multiplier = 1_000_000_000
    elif u in ("m", "min", "minute", "minutes"):
        multiplier = 60 * 1_000_000_000
    elif u in ("h", "hr", "hour", "hours"):
        multiplier = 3600 * 1_000_000_000
    elif u in ("d", "day", "days"):
        multiplier = 86400 * 1_000_000_000
    elif u in ("w", "week", "weeks"):
        multiplier = 7 * 86400 * 1_000_000_000
    else:
        raise ValueError(f"Unknown frequency unit: '{unit}' in '{freq}'")

    return count * multiplier


class DatetimeProperties:
    """Vectorized datetime accessors (.dt) for OpenKL Series."""

    def __init__(self, series):
        self._series = series
        col = series._col
        if col.type() != _openkl.DataType.Timestamp:
            # Attempt auto-conversion to timestamp column if string or int64
            self._col = _openkl.to_timestamp_column(col)
        else:
            self._col = col

    @property
    def year(self):
        from ..core.series import Series
        return Series(_openkl.temporal_extract_year(self._col))

    @property
    def month(self):
        from ..core.series import Series
        return Series(_openkl.temporal_extract_month(self._col))

    @property
    def day(self):
        from ..core.series import Series
        return Series(_openkl.temporal_extract_day(self._col))

    @property
    def hour(self):
        from ..core.series import Series
        return Series(_openkl.temporal_extract_hour(self._col))

    @property
    def minute(self):
        from ..core.series import Series
        return Series(_openkl.temporal_extract_minute(self._col))

    @property
    def second(self):
        from ..core.series import Series
        return Series(_openkl.temporal_extract_second(self._col))

    @property
    def microsecond(self):
        from ..core.series import Series
        return Series(_openkl.temporal_extract_microsecond(self._col))

    @property
    def nanosecond(self):
        from ..core.series import Series
        return Series(_openkl.temporal_extract_nanosecond(self._col))

    @property
    def dayofweek(self):
        from ..core.series import Series
        return Series(_openkl.temporal_extract_dayofweek(self._col))

    @property
    def dayofyear(self):
        from ..core.series import Series
        return Series(_openkl.temporal_extract_dayofyear(self._col))

    @property
    def quarter(self):
        from ..core.series import Series
        return Series(_openkl.temporal_extract_quarter(self._col))

    @property
    def is_leap_year(self):
        from ..core.series import Series
        return Series(_openkl.temporal_extract_is_leap_year(self._col))

    def floor(self, freq: Union[str, int]):
        from ..core.series import Series
        unit_ns = parse_duration_to_nanos(freq)
        return Series(_openkl.temporal_floor(self._col, unit_ns))

    def ceil(self, freq: Union[str, int]):
        from ..core.series import Series
        unit_ns = parse_duration_to_nanos(freq)
        return Series(_openkl.temporal_ceil(self._col, unit_ns))

    def round(self, freq: Union[str, int]):
        from ..core.series import Series
        unit_ns = parse_duration_to_nanos(freq)
        return Series(_openkl.temporal_round(self._col, unit_ns))

    def to_pydatetime(self) -> List[datetime.datetime]:
        """Convert timestamps to a Python list of datetime.datetime objects."""
        arr = self._series.to_numpy() # np.datetime64[ns]
        return [datetime.datetime.fromtimestamp(ts.astype('int64') / 1e9, tz=datetime.timezone.utc) for ts in arr]


def to_datetime(arg: Any, unit: str = "ns"):
    """Convert argument to an OpenKL Timestamp Series."""
    from ..core.series import Series

    if isinstance(arg, Series):
        if arg.dtype == "timestamp[ns]":
            return arg
        return Series(_openkl.to_timestamp_column(arg._col), name=arg.name)

    if isinstance(arg, np.ndarray):
        if np.issubdtype(arg.dtype, np.datetime64):
            arr_ns = np.ascontiguousarray(arg.astype("datetime64[ns]").view("int64"))
            col_int = _openkl.Column.from_numpy(arr_ns, _openkl.DeviceType.CPU, "datetime")
            return Series(_openkl.to_timestamp_column(col_int))
        elif np.issubdtype(arg.dtype, np.integer):
            # scale unit to ns
            scale = 1
            if unit == "s": scale = 1_000_000_000
            elif unit == "ms": scale = 1_000_000
            elif unit == "us": scale = 1_000
            arr_ns = np.ascontiguousarray(arg.astype("int64") * scale)
            col_int = _openkl.Column.from_numpy(arr_ns, _openkl.DeviceType.CPU, "datetime")
            return Series(_openkl.to_timestamp_column(col_int))

    if isinstance(arg, (list, tuple)):
        # Convert list of strings or datetimes
        if len(arg) > 0 and isinstance(arg[0], (str, bytes)):
            from ..core.series import Series
            temp_str = Series(list(arg))
            return Series(_openkl.to_timestamp_column(temp_str._col))
        elif len(arg) > 0 and isinstance(arg[0], (datetime.date, datetime.datetime)):
            nanos = []
            for dt in arg:
                if isinstance(dt, datetime.datetime):
                    ts = dt.timestamp()
                    nanos.append(int(ts * 1e9))
                else:
                    d_dt = datetime.datetime(dt.year, dt.month, dt.day)
                    nanos.append(int(d_dt.timestamp() * 1e9))
            arr_ns = np.ascontiguousarray(np.array(nanos, dtype="int64"))
            col_int = _openkl.Column.from_numpy(arr_ns, _openkl.DeviceType.CPU, "datetime")
            return Series(_openkl.to_timestamp_column(col_int))
        else:
            arr_ns = np.ascontiguousarray(np.array(arg, dtype="datetime64[ns]").view("int64"))
            col_int = _openkl.Column.from_numpy(arr_ns, _openkl.DeviceType.CPU, "datetime")
            return Series(_openkl.to_timestamp_column(col_int))

    if isinstance(arg, (str, bytes)):
        nanos = _openkl.temporal_parse_iso8601(str(arg))
        arr_ns = np.array([nanos], dtype="int64")
        col_int = _openkl.Column.from_numpy(arr_ns, _openkl.DeviceType.CPU, "datetime")
        return Series(_openkl.to_timestamp_column(col_int))

    raise TypeError(f"Cannot convert type {type(arg)} to OpenKL Datetime Series")


class Resampler:
    """Time-series resampler providing bucket-based aggregations (mean, sum, min, max, count)."""

    def __init__(self, df, rule: str, on: Optional[str] = None):
        self._df = df
        self._rule = rule
        self._unit_ns = parse_duration_to_nanos(rule)

        if on is None:
            # find first timestamp column
            ts_cols = [c for c in df.columns if df[c].dtype == "timestamp[ns]"]
            if not ts_cols:
                raise ValueError("No timestamp column found for resample. Specify 'on' explicitly.")
            self._on = ts_cols[0]
        else:
            if on not in df.columns:
                raise KeyError(f"Column '{on}' not found in DataFrame")
            self._on = on

        # Create bucketed timestamp column
        ts_col = df[self._on]._col
        if ts_col.type() != _openkl.DataType.Timestamp:
            ts_col = _openkl.to_timestamp_column(ts_col)
        self._bucket_col = _openkl.temporal_floor(ts_col, self._unit_ns)

    def _apply_agg(self, agg_func_name: str):
        from ..core.dataframe import DataFrame
        from ..core.series import Series

        bucket_name = f"{self._on}_bucket"
        # Create temp table with bucket column
        temp_dict = {c: self._df[c] for c in self._df.columns}
        temp_dict[bucket_name] = Series(self._bucket_col, name=bucket_name)
        df_bucketed = DataFrame(temp_dict)

        # Group by bucket
        gb = df_bucketed.groupby(bucket_name)
        agg_method = getattr(gb, agg_func_name)
        res = agg_method()

        # Sort by bucket timestamp
        res = res.sort_values(by=bucket_name, ascending=True)
        # Rename bucket column back to self._on
        cols_dict = {}
        for c in res.columns:
            if c == bucket_name or c == f"{bucket_name}_{agg_func_name}":
                cols_dict[self._on] = res[c]
            else:
                cols_dict[c] = res[c]
        return DataFrame(cols_dict)

    def mean(self):
        return self._apply_agg("mean")

    def sum(self):
        return self._apply_agg("sum")

    def min(self):
        return self._apply_agg("min")

    def max(self):
        return self._apply_agg("max")

    def count(self):
        return self._apply_agg("count")

    def agg(self, spec: Dict[str, Union[str, List[str]]]):
        from ..core.dataframe import DataFrame
        from ..core.series import Series

        bucket_name = f"{self._on}_bucket"
        temp_dict = {c: self._df[c] for c in self._df.columns}
        temp_dict[bucket_name] = Series(self._bucket_col, name=bucket_name)
        df_bucketed = DataFrame(temp_dict)

        gb = df_bucketed.groupby(bucket_name)
        res = gb.agg(spec)
        res = res.sort_values(by=bucket_name, ascending=True)
        cols_dict = {}
        for c in res.columns:
            if c == bucket_name:
                cols_dict[self._on] = res[c]
            else:
                cols_dict[c] = res[c]
        return DataFrame(cols_dict)


def merge_asof(
    left: Any,
    right: Any,
    on: str,
    by: Optional[str] = None,
    direction: str = "backward",
    tolerance: Optional[Union[str, int, float, datetime.timedelta]] = None,
    suffixes: tuple = ("_x", "_y")
):
    """High-performance as-of join aligning asynchronous time series."""
    from ..core.dataframe import DataFrame

    if not isinstance(left, DataFrame) or not isinstance(right, DataFrame):
        raise TypeError("merge_asof requires OpenKL DataFrame instances for both left and right")

    # Ensure on column is timestamp or int64
    tol_ns = -1
    if tolerance is not None:
        tol_ns = parse_duration_to_nanos(tolerance)

    left_on_col = left[on]._col
    if left_on_col.type() != _openkl.DataType.Timestamp and left_on_col.type() != _openkl.DataType.Int64:
        left[on] = to_datetime(left[on])

    right_on_col = right[on]._col
    if right_on_col.type() != _openkl.DataType.Timestamp and right_on_col.type() != _openkl.DataType.Int64:
        right[on] = to_datetime(right[on])

    res_table = _openkl.merge_asof(
        left._tbl,
        right._tbl,
        on,
        by or "",
        direction,
        tol_ns,
        suffixes[0],
        suffixes[1]
    )
    return DataFrame(res_table)
