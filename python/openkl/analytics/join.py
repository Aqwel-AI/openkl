"""
OpenKL High-Performance Join Engine (Phase 53)
Provides advanced As-Of tolerance matching (continuous numeric & temporal, exact match toggling),
multi-column partition matching, relational Cross, Semi, and Anti joins, and
parallel Sorted Merge joins.
"""

from typing import Union, List, Optional, Tuple, Any
import datetime
from .. import _openkl

def join_asof(
    left: Any,
    right: Any,
    on: str,
    by: Optional[Union[str, List[str], Tuple[str, ...]]] = None,
    direction: str = "backward",
    tolerance: Optional[Union[str, int, float, datetime.timedelta]] = None,
    allow_exact_matches: bool = True,
    suffixes: Tuple[str, str] = ("_x", "_y")
):
    """
    Advanced As-of Join aligning continuous numeric or timestamp series with tolerance bounding.

    Parameters
    ----------
    left : DataFrame
        Left DataFrame.
    right : DataFrame
        Right DataFrame.
    on : str
        Join key column name (Timestamp, Int64, Float64, Float32, etc.).
    by : str, list of str, optional
        Partition column(s) for independent partition matching (e.g. ['symbol', 'exchange']).
    direction : {'backward', 'forward', 'nearest'}, default 'backward'
        Whether to search for prior, subsequent, or nearest matches.
    tolerance : str, int, float, timedelta, optional
        Maximum distance between matching keys (e.g. '50ms', '1s', 1.5).
    allow_exact_matches : bool, default True
        If False, forces strict inequality (<, >, !=).
    suffixes : tuple of str, default ('_x', '_y')
        Suffixes to apply to overlapping column names.
    """
    from ..core.dataframe import DataFrame
    from .temporal import parse_duration_to_nanos, to_datetime

    if not isinstance(left, DataFrame) or not isinstance(right, DataFrame):
        raise TypeError("join_asof requires OpenKL DataFrame instances for both left and right")

    by_cols: List[str] = []
    if by is not None:
        if isinstance(by, str):
            by_cols = [by]
        elif isinstance(by, (list, tuple)):
            by_cols = list(by)
        else:
            raise TypeError(f"Invalid type for 'by': {type(by)}")

    left_on_col = left[on]._col
    right_on_col = right[on]._col

    tol_val: float = -1.0
    if tolerance is not None:
        if isinstance(tolerance, str):
            try:
                tol_val = float(parse_duration_to_nanos(tolerance))
                if left_on_col.type() != _openkl.DataType.Timestamp and left_on_col.type() != _openkl.DataType.Int64:
                    left = left.copy()
                    left[on] = to_datetime(left[on])
                if right_on_col.type() != _openkl.DataType.Timestamp and right_on_col.type() != _openkl.DataType.Int64:
                    right = right.copy()
                    right[on] = to_datetime(right[on])
            except ValueError:
                tol_val = float(tolerance)
        elif isinstance(tolerance, datetime.timedelta):
            tol_val = float(int(tolerance.total_seconds() * 1e9))
            if left_on_col.type() != _openkl.DataType.Timestamp and left_on_col.type() != _openkl.DataType.Int64:
                left = left.copy()
                left[on] = to_datetime(left[on])
            if right_on_col.type() != _openkl.DataType.Timestamp and right_on_col.type() != _openkl.DataType.Int64:
                right = right.copy()
                right[on] = to_datetime(right[on])
        else:
            tol_val = float(tolerance)

    tbl = _openkl.join_asof(
        left._tbl,
        right._tbl,
        str(on),
        [str(c) for c in by_cols],
        str(direction).lower(),
        float(tol_val),
        bool(allow_exact_matches),
        str(suffixes[0]),
        str(suffixes[1])
    )
    return DataFrame(tbl, device=left.device)


def cross_join(
    left: Any,
    right: Any,
    suffixes: Tuple[str, str] = ("_x", "_y")
):
    """
    Cross Join (Cartesian Product) between two DataFrames.
    """
    from ..core.dataframe import DataFrame

    if not isinstance(left, DataFrame) or not isinstance(right, DataFrame):
        raise TypeError("cross_join requires OpenKL DataFrame instances for both left and right")

    tbl = _openkl.cross_join(left._tbl, right._tbl, str(suffixes[0]), str(suffixes[1]))
    return DataFrame(tbl, device=left.device)


def semi_join(
    left: Any,
    right: Any,
    on: Optional[str] = None,
    left_on: Optional[str] = None,
    right_on: Optional[str] = None
):
    """
    Semi Join: returns rows from left that have a matching key in right.
    """
    from ..core.dataframe import DataFrame

    if not isinstance(left, DataFrame) or not isinstance(right, DataFrame):
        raise TypeError("semi_join requires OpenKL DataFrame instances for both left and right")

    if on is not None:
        left_on = on
        right_on = on
    if left_on is None or right_on is None:
        raise ValueError("Must specify either `on` or both `left_on` and `right_on`")

    tbl = _openkl.semi_join(left._tbl, right._tbl, str(left_on), str(right_on))
    return DataFrame(tbl, device=left.device)


def anti_join(
    left: Any,
    right: Any,
    on: Optional[str] = None,
    left_on: Optional[str] = None,
    right_on: Optional[str] = None
):
    """
    Anti Join: returns rows from left that have NO matching key in right.
    """
    from ..core.dataframe import DataFrame

    if not isinstance(left, DataFrame) or not isinstance(right, DataFrame):
        raise TypeError("anti_join requires OpenKL DataFrame instances for both left and right")

    if on is not None:
        left_on = on
        right_on = on
    if left_on is None or right_on is None:
        raise ValueError("Must specify either `on` or both `left_on` and `right_on`")

    tbl = _openkl.anti_join(left._tbl, right._tbl, str(left_on), str(right_on))
    return DataFrame(tbl, device=left.device)


def merge_sorted(
    left: Any,
    right: Any,
    on: Optional[str] = None,
    left_on: Optional[str] = None,
    right_on: Optional[str] = None,
    how: str = "inner",
    suffixes: Tuple[str, str] = ("_x", "_y")
):
    """
    Parallel two-pointer Sorted Merge Join on pre-sorted DataFrames.
    Operates in O(N + M) with zero hash table memory overhead.
    """
    from ..core.dataframe import DataFrame

    if not isinstance(left, DataFrame) or not isinstance(right, DataFrame):
        raise TypeError("merge_sorted requires OpenKL DataFrame instances for both left and right")

    if on is not None:
        left_on = on
        right_on = on
    if left_on is None or right_on is None:
        raise ValueError("Must specify either `on` or both `left_on` and `right_on`")

    how_lower = how.lower()
    if how_lower == "inner":
        join_type = _openkl.JoinType.Inner
    elif how_lower == "left":
        join_type = _openkl.JoinType.Left
    elif how_lower == "right":
        join_type = _openkl.JoinType.Right
    elif how_lower in ("outer", "full"):
        join_type = _openkl.JoinType.Outer
    elif how_lower == "semi":
        join_type = _openkl.JoinType.Semi
    elif how_lower == "anti":
        join_type = _openkl.JoinType.Anti
    else:
        raise ValueError(f"Unsupported join type for merge_sorted: {how}")

    tbl = _openkl.merge_sorted(
        left._tbl,
        right._tbl,
        str(left_on),
        str(right_on),
        join_type,
        str(suffixes[0]),
        str(suffixes[1])
    )
    return DataFrame(tbl, device=left.device)
