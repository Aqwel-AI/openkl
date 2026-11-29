import re
import datetime
from typing import Union, List, Optional, Any, Dict, Tuple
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
    elif u in ("mo", "mon", "month", "months"):
        multiplier = 30 * 86400 * 1_000_000_000
    elif u in ("y", "yr", "year", "years"):
        multiplier = 365 * 86400 * 1_000_000_000
    else:
        raise ValueError(f"Unknown frequency unit: '{unit}' in '{freq}'")

    return count * multiplier


class Resampler:
    """
    High-performance time-series resampler providing bucket-based aggregations
    (OHLC, mean, sum, min, max, count, first, last, std, var) and regular-grid imputation.
    """

    def __init__(
        self,
        df,
        rule: str,
        on: Optional[str] = None,
        closed: str = "left",
        label: str = "left",
    ):
        from ..core.dataframe import DataFrame

        if not isinstance(df, DataFrame):
            raise TypeError("df must be an OpenKL DataFrame")

        self._df = df
        self._rule = str(rule)
        self._rule_ns = parse_duration_to_nanos(rule)
        self._closed = str(closed).lower()
        self._label = str(label).lower()

        if on is None:
            ts_cols = [c for c in df.columns if df[c].dtype == "timestamp[ns]" or df[c]._col.type() == _openkl.DataType.Timestamp]
            if not ts_cols:
                raise ValueError("No timestamp column found for resample. Specify 'on' explicitly.")
            self._on = ts_cols[0]
        else:
            if on not in df.columns:
                raise KeyError(f"Column '{on}' not found in DataFrame")
            self._on = on

        # Ensure timestamp column
        ts_col = self._df[self._on]._col
        if ts_col.type() != _openkl.DataType.Timestamp and ts_col.type() != _openkl.DataType.Int64:
            from ..core.series import Series
            self._df = self._df.copy()
            self._df[self._on] = Series(_openkl.to_timestamp_column(ts_col), name=self._on)

    def ohlc(self, col: Optional[str] = None):
        """
        Compute financial Open, High, Low, Close (OHLC) aggregation.
        """
        from ..core.dataframe import DataFrame

        if col is None:
            # find first numeric non-timestamp column
            num_cols = [
                c for c in self._df.columns
                if c != self._on and self._df[c]._col.type() in (
                    _openkl.DataType.Float32, _openkl.DataType.Float64,
                    _openkl.DataType.Int32, _openkl.DataType.Int64
                )
            ]
            if not num_cols:
                raise ValueError("No numeric column found for OHLC aggregation")
            target_col = num_cols[0]
        else:
            if col not in self._df.columns:
                raise KeyError(f"Column '{col}' not found in DataFrame")
            target_col = col

        ts_col = self._df[self._on]._col
        val_col = self._df[target_col]._col

        tbl = _openkl.resample_ohlc(ts_col, val_col, self._rule_ns, self._closed, self._label)
        return DataFrame(tbl, device=self._df.device)

    def agg(self, spec: Union[str, Dict[str, Union[str, List[str]]], List[str]]):
        """
        Multi-column resample aggregation supporting dictionary mapping or uniform ops.
        Example:
            df.resample('5min').agg({'price': ['open', 'high', 'low', 'close'], 'volume': 'sum'})
        """
        from ..core.dataframe import DataFrame

        # Build list of (col_name, op_name)
        aggs: List[Tuple[str, str]] = []

        if isinstance(spec, str):
            op = spec.lower()
            for c in self._df.columns:
                if c != self._on:
                    aggs.append((c, op))
        elif isinstance(spec, (list, tuple)):
            for op in spec:
                op_str = str(op).lower()
                for c in self._df.columns:
                    if c != self._on:
                        aggs.append((c, op_str))
        elif isinstance(spec, dict):
            for c, ops in spec.items():
                if isinstance(ops, str):
                    aggs.append((c, ops.lower()))
                elif isinstance(ops, (list, tuple)):
                    for op in ops:
                        aggs.append((c, str(op).lower()))
                else:
                    raise TypeError(f"Invalid aggregation specification for column '{c}': {ops}")
        else:
            raise TypeError(f"Invalid agg specification type: {type(spec)}")

        if not aggs:
            raise ValueError("No aggregations specified for resample")

        tbl = _openkl.resample_table(
            self._df._tbl,
            self._on,
            self._rule_ns,
            aggs,
            self._closed,
            self._label
        )
        return DataFrame(tbl, device=self._df.device)

    def mean(self):
        return self.agg("mean")

    def sum(self):
        return self.agg("sum")

    def min(self):
        return self.agg("min")

    def max(self):
        return self.agg("max")

    def first(self):
        return self.agg("first")

    def last(self):
        return self.agg("last")

    def count(self):
        return self.agg("count")

    def std(self):
        return self.agg("std")

    def var(self):
        return self.agg("var")

    def median(self):
        return self.agg("median")

    def ffill(self, limit: Optional[int] = None):
        """Resample with forward fill to regular intervals."""
        res = self.first()
        return res.ffill(limit=limit)

    def bfill(self, limit: Optional[int] = None):
        """Resample with backward fill to regular intervals."""
        res = self.first()
        return res.bfill(limit=limit)

    def interpolate(self, method: str = "linear"):
        """Resample with linear interpolation across regular intervals."""
        res = self.first()
        return res.interpolate(method=method)


class TimeRolling:
    """
    Time-based rolling window calculation over a duration specification (e.g. '30s', '5min').
    Evaluates rolling statistics with nanosecond-precision window bounds.
    """

    def __init__(
        self,
        obj,
        window: str,
        on: Optional[str] = None,
        min_periods: Optional[int] = None,
    ):
        from ..core.dataframe import DataFrame
        from ..core.series import Series

        self._obj = obj
        self._is_series = isinstance(obj, Series)
        self._window_str = str(window)
        self._window_ns = parse_duration_to_nanos(window)
        self._min_periods = int(min_periods) if min_periods is not None else 1

        if self._is_series:
            if on is None:
                raise ValueError("Time-based rolling on Series requires 'on' timestamp series or column")
            self._ts_col = on._col if hasattr(on, "_col") else on
        else:
            if on is None:
                ts_cols = [c for c in obj.columns if obj[c].dtype == "timestamp[ns]" or obj[c]._col.type() == _openkl.DataType.Timestamp]
                if not ts_cols:
                    raise ValueError("No timestamp column found for time rolling. Specify 'on' explicitly.")
                self._on = ts_cols[0]
            else:
                self._on = on
            self._ts_col = obj[self._on]._col

        if self._ts_col.type() != _openkl.DataType.Timestamp and self._ts_col.type() != _openkl.DataType.Int64:
            self._ts_col = _openkl.to_timestamp_column(self._ts_col)

    def _apply_op(self, op_name: str):
        from ..core.dataframe import DataFrame
        from ..core.series import Series

        fn_map = {
            "mean": _openkl.rolling_time_mean,
            "sum": _openkl.rolling_time_sum,
            "min": _openkl.rolling_time_min,
            "max": _openkl.rolling_time_max,
            "count": _openkl.rolling_time_count,
            "std": lambda ts, v, w, mp: _openkl.rolling_time_std(ts, v, w, mp, 1),
            "var": lambda ts, v, w, mp: _openkl.rolling_time_var(ts, v, w, mp, 1),
        }

        if op_name not in fn_map:
            raise ValueError(f"Unsupported time rolling operation: {op_name}")
        fn = fn_map[op_name]

        if self._is_series:
            val_col = self._obj._col
            out_col = fn(self._ts_col, val_col, self._window_ns, self._min_periods)
            return Series(out_col, name=self._obj.name, device=self._obj.device)
        else:
            data = {}
            for c in self._obj.columns:
                if c == self._on:
                    data[c] = self._obj[c]
                elif self._obj[c]._col.type() in (
                    _openkl.DataType.Float32, _openkl.DataType.Float64,
                    _openkl.DataType.Int32, _openkl.DataType.Int64
                ):
                    out_col = fn(self._ts_col, self._obj[c]._col, self._window_ns, self._min_periods)
                    data[c] = Series(out_col, name=c, device=self._obj.device)
                else:
                    data[c] = self._obj[c]
            return DataFrame(data, device=self._obj.device)

    def mean(self):
        return self._apply_op("mean")

    def sum(self):
        return self._apply_op("sum")

    def min(self):
        return self._apply_op("min")

    def max(self):
        return self._apply_op("max")

    def std(self):
        return self._apply_op("std")

    def var(self):
        return self._apply_op("var")

    def count(self):
        return self._apply_op("count")
