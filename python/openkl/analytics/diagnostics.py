"""CPU diagnostics using OpenKL columns and the existing NumPy dependency."""

from bisect import bisect_right
import math
from numbers import Real

import numpy as np


def _numeric(frame, column):
    if column not in frame.columns:
        raise KeyError(column)
    series = frame[column]
    values = np.asarray(series.to_numpy())
    if values.ndim != 1 or values.dtype.kind not in "iuf":
        raise TypeError(f"Column {column!r} must contain scalar numeric values")
    valid = ~np.asarray(series.is_null().to_numpy(), dtype=bool)
    valid &= np.isfinite(values)
    return values, valid


def _columns(frame, columns):
    if columns is None:
        columns = frame.columns
    elif isinstance(columns, str):
        columns = [columns]
    else:
        columns = list(columns)
    if len(set(columns)) != len(columns):
        raise ValueError("columns must not contain duplicates")
    for name in columns:
        if name not in frame.columns:
            raise KeyError(name)
    return columns


def outlier_scores(frame, columns=None):
    """Return absolute modified z-scores for selected numeric columns.

    Scores are ``0.6744897501960817 * abs(x - median) / MAD``.
    Nulls and nonfinite inputs receive NaN. With zero MAD, values equal to
    the median score zero and other finite values score infinity. This
    descriptive score does not choose a detection threshold automatically.
    All columns are selected by default; nonnumeric columns raise TypeError.
    """
    from..core.dataframe import DataFrame

    result = {}
    for name in _columns(frame, columns):
        values, valid = _numeric(frame, name)
        scores = np.full(len(values), np.nan, dtype=np.float64)
        clean = values[valid].astype(np.float64)
        if clean.size:
            # Preserve the score under rescaling, avoiding overflow in the
            # even-sample median or subtraction of extreme finite values.
            scale = np.max(np.abs(clean))
            if scale > np.finfo(np.float64).max / 4:
                clean = clean / scale
            median = np.median(clean)
            distance = np.abs(clean - median)
            mad = np.median(distance)
            if mad == 0:
                scores[valid] = np.where(distance == 0, 0.0, np.inf)
            else:
                scores[valid] = 0.6744897501960817 * (distance / mad)
        result[name] = scores
    return DataFrame(result, device="cpu")


def drift_report(frame, reference, columns=None):
    """Compare numeric distributions against a reference DataFrame.

    Return a dict keyed by column, containing finite counts, invalid rates
    (null, NaN or infinity), and the two-sample empirical KS distance in [0, 1].
    The distance is NaN when either column has no finite observations. No
    p-value or automatic drift decision is inferred. Different row counts
    are supported; columns must exist in both frames and be scalar numeric.
    """
    from..core.dataframe import DataFrame

    if not isinstance(reference, DataFrame):
        raise TypeError("reference must be an OpenKL DataFrame")
    report = {}
    for name in _columns(frame, columns):
        current, current_valid = _numeric(frame, name)
        baseline, baseline_valid = _numeric(reference, name)
        a = np.sort(current[current_valid]).tolist()
        b = np.sort(baseline[baseline_valid]).tolist()
        distance = float("nan")
        if a and b:
            # Python scalars preserve int64 precision, including mixed dtypes.
            support = sorted(set(a) | set(b))
            distance = max(abs(bisect_right(a, x) / len(a)
                               - bisect_right(b, x) / len(b))
                           for x in support)
        report[name] = {
            "current_count": len(a),
            "reference_count": len(b),
            "current_invalid_rate": float(1 - len(a) / len(current)) if len(current) else float("nan"),
            "reference_invalid_rate": float(1 - len(b) / len(baseline)) if len(baseline) else float("nan"),
            "ks_distance": float(distance),
        }
    return report


def sessionize(frame, on, gap, by=None, name="session_id"):
    """Return int64 session IDs aligned to the original rows.

    Process events chronologically, retaining input order for timestamp ties.
    Start a session when the time since that group's last event is strictly
    greater than gap. IDs are globally unique, zero-based and assigned in
    chronological order. ``on`` must be finite numeric times; gap uses the
    same units. ``by`` is a column name or sequence of scalar key columns.
    Null/nonfinite times and keys are rejected. The input is never mutated.
    """
    from..core.series import Series

    if isinstance(gap, bool) or not isinstance(gap, Real) or not math.isfinite(gap) or gap < 0:
        raise ValueError("gap must be a finite, nonnegative number")
    times, valid = _numeric(frame, on)
    if not valid.all():
        raise ValueError("Session times must be finite and non-null")
    keys = _columns(frame, [] if by is None else by)
    key_values = []
    for column in keys:
        series = frame[column]
        if np.asarray(series.is_null().to_numpy(), dtype=bool).any():
            raise ValueError("Session keys must be non-null")
        values = series.to_list()
        for value in values:
            if isinstance(value, Real) and not math.isfinite(value):
                raise ValueError("Session keys must be finite")
            try:
                hash(value)
            except TypeError as exc:
                raise TypeError("Session keys must be hashable scalar values") from exc
        key_values.append(values)
    ids = np.empty(len(times), dtype=np.int64)
    previous = {}
    next_id = 0
    for row in np.argsort(times, kind="stable"):
        key = tuple(values[row] for values in key_values)
        time = times[row].item()
        last = previous.get(key)
        if last is None or time - last[0] > gap:
            session = next_id
            next_id += 1
        else:
            session = last[1]
        ids[row] = session
        previous[key] = (time, session)
    return Series(ids, name=name, device="cpu")
