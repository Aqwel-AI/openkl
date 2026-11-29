"""Shared scalar-column contracts for the custom analytics API."""

import hashlib
import json
import math
from numbers import Integral, Real

import numpy as np

from..diagnostics import _columns, _numeric


def columns(frame, names=None, *, nonempty=True):
    result = _columns(frame, names)
    if nonempty and not result:
        raise ValueError("Select at least one column")
    return result


def check_frame(frame):
    from...core.dataframe import DataFrame
    if not isinstance(frame, DataFrame):
        raise TypeError("Expected an OpenKL DataFrame")
    return frame


class ColumnView:
    """One-shot typed view. It is local to the caller and must not be cached."""

    __slots__ = ("series", "kind", "_values", "nulls")

    def __init__(self, series, kind, values, nulls):
        self.series = series
        self.kind = kind
        self._values = values
        self.nulls = nulls

    @property
    def values(self):
        # Materialized on first use: text columns become NumPy object arrays,
        # which native key paths never need.
        if self._values is None:
            self._values = np.asarray(self.series.to_numpy())
        return self._values

    @values.setter
    def values(self, value):
        self._values = value


def require_scalar(frame, name):
    """Reject nested, vector, and decimal columns from dtype metadata."""
    columns(frame, [name])
    series = frame[name]
    if getattr(series, "_list_col", None) is not None or getattr(series, "_struct_col", None) is not None:
        raise TypeError(f"Column {name!r} must be a supported scalar column")
    kind = str(series._col.type()).split(".")[-1]
    if kind in {"Vector", "Decimal128"}:
        raise TypeError(f"Column {name!r} must be a supported scalar column")
    return series, kind


def column_view(frame, name):
    series, kind = require_scalar(frame, name)
    nulls = np.asarray(series.is_null().to_numpy(), dtype=bool)
    return ColumnView(series, kind, None, nulls)


def python_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    return value


def values_from_view(view):
    if view.values.dtype.kind == "M":
        data = view.series.to_list()
    else:
        data = view.values.tolist()
        if view.kind == "Bool":
            data = [bool(v) for v in data]
    if not view.nulls.any():
        return data
    return [None if view.nulls[i] else data[i] for i in range(len(data))]


def scalar_values(frame, name):
    return values_from_view(column_view(frame, name))


def numeric(frame, name, *, finite=False):
    view = column_view(frame, name)
    values = view.values
    if getattr(values, "ndim", 1) != 1 or values.dtype.kind not in "iuf":
        raise TypeError(f"Column {name!r} must contain scalar numeric values")
    valid = ~view.nulls
    if values.dtype.kind == "f":
        valid &= np.isfinite(values)
    if finite and not valid.all():
        raise ValueError(f"Column {name!r} must be finite and non-null")
    return values, valid


def _invalid_key_mask(view):
    invalid = view.nulls
    if view.kind in {"String", "Categorical", "Bool", "Timestamp"}:
        return invalid  # no nonfinite values possible; skip materializing text
    if view.values.dtype.kind == "f":
        invalid = invalid | ~np.isfinite(view.values)
    elif view.kind not in {"String", "Categorical", "Bool", "Timestamp"} and view.values.dtype.kind == "O":
        values = view.values
        extra = np.fromiter((nonfinite(v) for v in values), dtype=bool, count=len(values))
        invalid = invalid | extra
    return invalid


def ensure_valid_keys(views):
    for view in views:
        if np.any(_invalid_key_mask(view)):
            raise ValueError("Keys must be finite and non-null")


def key_rows(frame, names, *, allow_null=True, precise_time=False):
    names = columns(frame, names)
    views = [column_view(frame, name) for name in names]
    if not allow_null:
        ensure_valid_keys(views)
    values = []
    for view in views:
        if precise_time and view.values.dtype.kind == "M":
            values.append([None if missing else str(value) for value, missing in zip(view.values, view.nulls)])
        else:
            values.append(values_from_view(view))
    return list(zip(*values))


def factor_keys(frames):
    """Return one integer code per row, shared by equal compound keys.

    ``frames`` is a sequence of column-view sequences. Codes are local to this
    call. Null and nonfinite keys must already have been rejected.
    """
    widths = [len(frame) for frame in frames]
    if any(width != widths[0] for width in widths):
        raise ValueError("Key columns must have the same arity")
    if not frames or not frames[0]:
        raise ValueError("Select at least one column")
    native = _factor_keys_native(frames)
    if native is not None:
        return native
    parts = []
    for column in range(widths[0]):
        stacked = np.concatenate([frame[column].values for frame in frames])
        if stacked.dtype.kind == "f":
            stacked[stacked == 0] = 0.0
        _, inverse = np.unique(stacked, return_inverse=True)
        parts.append(inverse.astype(np.int64, copy=False))
    combined = parts[0] if len(parts) == 1 else np.unique(np.column_stack(parts), axis=0, return_inverse=True)[1]
    combined = np.asarray(combined, dtype=np.int64)
    offsets = np.cumsum([0] + [len(frame[0].values) for frame in frames])
    return [combined[offsets[i]:offsets[i + 1]] for i in range(len(frames))]


# Key types whose native hash grouping has the same equality as np.unique.
# Floats are excluded: native grouping hashes bits, so -0.0 and 0.0 would differ.
_NATIVE_FACTOR_KINDS = {"String", "Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16",
                        "UInt32", "UInt64", "Bool", "Timestamp"}
_INTEGER_KINDS = {"Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64"}


def _factor_keys_native(frames):
    """Hash-based codes for string or compound keys, or None to use np.unique.

    Codes only need to be equal exactly when keys are equal; callers never rely
    on code order. A single integer column stays on np.unique, which is faster.
    """
    from ... import _openkl
    width = len(frames[0])
    first = frames[0]
    kinds = [view.kind for view in first]
    if width == 1 and kinds[0] in _INTEGER_KINDS:
        dense = _factor_dense_integers([frame[0].values for frame in frames])
        if dense is not None:
            return dense
    names = []
    for column, view in enumerate(first):
        name = view.series._col.name
        if callable(name):
            name = name()
        names.append(name)
    if len(set(names)) != width:
        return None
    tables = []
    for frame in frames:
        cols = []
        for column, view in enumerate(frame):
            col = view.series._col
            name = col.name() if callable(col.name) else col.name
            if view.kind != kinds[column] or view.kind not in _NATIVE_FACTOR_KINDS or name != names[column]:
                return None
            cols.append(col)
        tables.append(_openkl.Table(cols))
    lengths = [len(frame[0].nulls) for frame in frames]
    if sum(lengths) == 0:
        return None
    table = tables[0] if len(tables) == 1 else _openkl.concat_tables(tables)
    codes = _openkl.GroupBy(table, names).group_ids_array()
    if len(codes) != sum(lengths):
        return None
    offsets = np.cumsum([0] + lengths)
    return [codes[offsets[i]:offsets[i + 1]] for i in range(len(frames))]


def _factor_dense_integers(arrays):
    """Codes value - min for one integer key column with a compact range, else None."""
    if not arrays or any(a.ndim != 1 or a.dtype.kind not in "iu" for a in arrays):
        return None
    if len({a.dtype for a in arrays}) != 1:
        return None
    total = sum(len(a) for a in arrays)
    if total == 0:
        return None
    lo = min(int(a.min()) for a in arrays if len(a))
    hi = max(int(a.max()) for a in arrays if len(a))
    if hi - lo > 4 * total + 1024 or lo < -2 ** 62 or hi > 2 ** 62:
        return None
    return [a.astype(np.int64) - lo for a in arrays]


def value_at(view, row):
    if view.nulls[row]:
        return None
    return python_scalar(view.values[row])


def paired_equal(left_view, right_view, left_rows, right_rows, rtol, atol):
    left_rows = np.asarray(left_rows, dtype=np.int64)
    right_rows = np.asarray(right_rows, dtype=np.int64)
    if len(left_rows) == 0:
        return np.empty(0, dtype=bool)
    an = left_view.nulls[left_rows]
    bn = right_view.nulls[right_rows]
    av = left_view.values[left_rows]
    bv = right_view.values[right_rows]
    same = av.dtype == bv.dtype and av.dtype.kind in "iufbM"
    if same and not rtol and not atol:
        raw = av == bv
    elif av.dtype.kind == "f" and bv.dtype.kind == "f" and av.dtype == bv.dtype:
        both_finite = np.isfinite(av) & np.isfinite(bv)
        raw = (av == bv) | (both_finite & (np.abs(av - bv) <= atol + rtol * np.abs(bv)))
    else:
        raw = np.fromiter(
            (_equal_python(python_scalar(av[i]), python_scalar(bv[i]), rtol, atol) for i in range(len(av))),
            dtype=bool, count=len(av))
    return (an & bn) | (~an & ~bn & raw)


def _equal_python(a, b, rtol, atol):
    if a == b:
        return True
    if a is None or b is None:
        return False
    if isinstance(a, Real) and isinstance(b, Real) and (rtol or atol):
        if not math.isfinite(a) or not math.isfinite(b):
            return False
        return abs(a - b) <= atol + rtol * abs(b)
    return False


def join_positions(left_codes, right_codes, how):
    """Left-order matches, interleaved unmatched left rows, then unmatched right rows."""
    left_codes = np.asarray(left_codes, dtype=np.int64)
    right_codes = np.asarray(right_codes, dtype=np.int64)
    if len(left_codes) == 0 and len(right_codes) == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty.copy(), [], []
    n_codes = int(max(left_codes.max(initial=-1), right_codes.max(initial=-1))) + 1
    right_freq = np.bincount(right_codes, minlength=n_codes) if len(right_codes) else np.zeros(n_codes, dtype=np.int64)
    left_freq = np.bincount(left_codes, minlength=n_codes) if len(left_codes) else np.zeros(n_codes, dtype=np.int64)
    left_match = right_freq[left_codes] if len(left_codes) else np.empty(0, dtype=np.int64)
    unmatched_left = np.flatnonzero(left_match == 0).tolist() if len(left_codes) else []
    unmatched_right = np.flatnonzero(left_freq[right_codes] == 0).tolist() if len(right_codes) else []
    keep_left = how in {"left", "outer"}
    emit = np.where(left_match == 0, 1 if keep_left else 0, left_match) if len(left_codes) else np.empty(0, dtype=np.int64)
    if len(right_codes):
        order = np.argsort(right_codes, kind="stable")
        sorted_codes = right_codes[order]
        change = np.empty(len(order), dtype=bool)
        change[0] = True
        if len(order) > 1:
            change[1:] = sorted_codes[1:] != sorted_codes[:-1]
        starts = np.full(n_codes, -1, dtype=np.int64)
        starts[sorted_codes[change]] = np.flatnonzero(change)
    else:
        order = np.empty(0, dtype=np.int64)
        starts = np.full(n_codes, -1, dtype=np.int64)
    if emit.sum() if len(emit) else 0:
        left_out = np.repeat(np.arange(len(left_codes), dtype=np.int64), emit)
        code_rep = np.repeat(left_codes, emit)
        block = np.cumsum(emit) - emit
        within = np.arange(len(left_out), dtype=np.int64) - np.repeat(block, emit)
        matched_row = np.repeat(left_match != 0, emit)
        right_out = np.empty(len(left_out), dtype=np.int64)
        right_out[~matched_row] = -1
        if matched_row.any():
            right_out[matched_row] = order[starts[code_rep[matched_row]] + within[matched_row]]
    else:
        left_out = np.empty(0, dtype=np.int64)
        right_out = np.empty(0, dtype=np.int64)
    if how in {"right", "outer"} and unmatched_right:
        left_out = np.concatenate([left_out, np.full(len(unmatched_right), -1, dtype=np.int64)])
        right_out = np.concatenate([right_out, np.asarray(unmatched_right, dtype=np.int64)])
    return left_out, right_out, unmatched_left, unmatched_right


def nonfinite(value):
    return isinstance(value, Real) and not math.isfinite(value)


def groups(keys):
    result = {}
    for row, key in enumerate(keys):
        result.setdefault(key, []).append(row)
    return result


def positive_int(value, name, *, zero=False):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < (0 if zero else 1):
        raise ValueError(f"{name} must be {'nonnegative' if zero else 'positive'} integer")
    return int(value)


def real(value, name, *, low=None, high=None):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(f"{name} must be between {low} and {high}")
    return int(value) if isinstance(value, Integral) else float(value)


def series(values, name, *, kind=None):
    """Build a CPU Series, preserving missing strings as real bitmap nulls."""
    from...core.series import Series
    from... import _openkl
    missing = [v is None for v in values]
    if kind == "text":
        data = np.asarray(["" if v is None else v for v in values], dtype=str)
    else:
        data = np.asarray([np.nan if v is None else v for v in values], dtype=np.float64)
    result = Series(data, name=name, device="cpu")
    if any(missing):
        result = Series(_openkl.set_null_mask(
            result._col, Series(np.asarray(missing, dtype=bool))._col), name=name, device="cpu")
    return result


def transformed(frame, replacements, parameters=None, *, owned=False, precomputed_changes=None):
    """Copy rows while preserving untouched dtypes and null bitmaps.

    ``owned=True`` replaces columns on the caller's private frame instead of
    gathering a second copy. The caller must already own that frame.
    ``precomputed_changes`` maps a column name to its change records, in row
    order, when the caller can derive them more cheaply than a full comparison.
    """
    result = frame if owned else gather(frame, np.arange(len(frame), dtype=np.uint64))
    changes = []
    precomputed_changes = precomputed_changes or {}
    for name, replacement in replacements.items():
        if name in precomputed_changes:
            changes.extend(precomputed_changes[name])
            result[name] = replacement
            continue
        before = scalar_values(frame, name)
        after = scalar_values_from_series(replacement)
        for row, (old, new) in enumerate(zip(before, after)):
            if old != new:
                changes.append({"row": row, "column": name, "before": old, "after": new})
        result[name] = replacement
    return {"data": result, "changes": changes, "parameters": parameters or {}}


def scalar_values_from_series(value):
    mask = value.is_null().to_list()
    return [None if mask[i] else v for i, v in enumerate(value.to_list())]


def fraction_split(fractions):
    values = [real(v, "fraction", low=0, high=1) for v in fractions]
    total = math.fsum(values)
    if len(values) < 2 or not math.isclose(total, 1.0, rel_tol=0, abs_tol=1e-12):
        raise ValueError("fractions must contain at least two entries summing to one")
    boundaries = np.minimum(np.cumsum(np.asarray(values) / total), 1.0)
    boundaries[-1] = 1.0
    return boundaries


def hash_fraction(key, seed):
    # Tagged JSON avoids delimiter ambiguity and Python's randomized hash.
    encoded = []
    for value in key:
        if value is None:
            encoded.append(["null", None])
        elif isinstance(value, bool):
            encoded.append(["bool", value])
        elif isinstance(value, Integral):
            encoded.append(["int", str(value)])
        elif isinstance(value, Real):
            if not math.isfinite(value):
                raise ValueError("Hash keys must be finite")
            encoded.append(["float", (0.0 if value == 0 else float(value)).hex()])
        elif isinstance(value, str):
            encoded.append(["str", value])
        else:
            raise TypeError("Hash keys must be scalar strings, numbers, booleans or nulls")
    payload = json.dumps([seed, encoded], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    # Exactly representable fraction, always strictly below one.
    return (int.from_bytes(digest[:8], "big") >> 11) / 2**53


def split_result(frame, positions):
    rows = [np.asarray(sorted(part), dtype=np.int64) for part in positions]
    return {"data": [gather(frame, part) for part in rows], "positions": rows}


def gather(frame, positions):
    """Native row gather plus explicit restoration of scalar validity masks.

    The current native take implementation does not propagate every bitmap.
    Masked categoricals cannot be restored without losing their dtype through
    set_null_mask, so reject that case rather than silently change the schema.
    """
    from...core.series import Series
    from... import _openkl
    positions = np.asarray(positions, dtype=np.uint64)
    if getattr(_openkl, "_gather_preserves_nulls", False):
        for name in frame.columns:
            require_scalar(frame, name)
        return frame.take(positions)
    masks = {}
    for name in frame.columns:
        require_scalar(frame, name)
        mask = np.asarray(frame[name].is_null().to_numpy(), dtype=bool)[positions]
        if mask.any():
            if str(frame[name]._col.type()).endswith(".Categorical"):
                raise TypeError("Gathering categoricals with null bitmaps is unsupported")
            masks[name] = mask
    result = frame.take(positions)
    for name, mask in masks.items():
        result[name] = Series(_openkl.set_null_mask(result[name]._col, Series(mask)._col), name=name)
    return result
