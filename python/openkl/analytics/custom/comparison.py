"""Explain categorical, schema, record, aggregate and sequential changes."""

from collections import Counter
from numbers import Real
import math

import numpy as np

from ._utils import (check_frame, column_view, columns as select_columns, ensure_valid_keys,
                     factor_keys, groups, key_rows, numeric, paired_equal, positive_int, real,
                     scalar_values, value_at)


def _paired_columns(frame, reference, names, *, nonempty=True):
    names = select_columns(frame, names, nonempty=nonempty)
    select_columns(reference, names, nonempty=nonempty)
    return names


def _equal(a, b, rtol, atol):
    if a == b:
        return True
    if a is None or b is None:
        return False
    if isinstance(a, Real) and isinstance(b, Real) and (rtol or atol):
        if not math.isfinite(a) or not math.isfinite(b):
            return False
        return abs(a - b) <= atol + rtol * abs(b)
    return False


class ComparisonFunctions:
    def categorical_drift(self, reference, columns, *, include_missing=True):
        """Return total variation distance, frequencies and new/disappeared categories.

        Nulls are a category by default. Distance is None when either sample
        has zero included observations; otherwise it lies in [0,1].
        """
        reference = check_frame(reference)
        if not isinstance(include_missing, bool):
            raise TypeError("include_missing must be bool")
        report = {}
        for name in _paired_columns(self._frame, reference, columns):
            current = scalar_values(self._frame, name)
            baseline = scalar_values(reference, name)
            a = Counter(v for v in current if include_missing or v is not None)
            b = Counter(v for v in baseline if include_missing or v is not None)
            total_a, total_b = sum(a.values()), sum(b.values())
            categories = list(dict.fromkeys(list(b) + list(a)))
            frequencies = [{"value": value, "current_count": a[value], "reference_count": b[value],
                            "current_fraction": a[value] / total_a if total_a else None,
                            "reference_fraction": b[value] / total_b if total_b else None}
                           for value in categories]
            distance = sum(abs(a[v] / total_a - b[v] / total_b) for v in categories) / 2 if total_a and total_b else None
            report[name] = {"total_variation": distance, "new_categories": [v for v in a if v not in b],
                            "disappeared_categories": [v for v in b if v not in a], "categories": frequencies}
        return report

    def missingness_drift(self, reference, columns=None):
        """Return null counts/rates and current-minus-reference rate changes.

        Empty inputs have rate=None. Infinities are not counted as missing.
        """
        reference = check_frame(reference)
        report = {}
        for name in _paired_columns(self._frame, reference, columns, nonempty=False):
            a, b = scalar_values(self._frame, name), scalar_values(reference, name)
            ca, cb = a.count(None), b.count(None)
            ra, rb = ca / len(a) if a else None, cb / len(b) if b else None
            report[name] = {"current_missing": ca, "reference_missing": cb,
                            "current_rate": ra, "reference_rate": rb,
                            "delta": ra - rb if ra is not None and rb is not None else None}
        return report

    def schema_diff(self, reference):
        """Return added/removed columns, exact dtype changes and common-column reordering."""
        reference = check_frame(reference)
        current, baseline = self._frame.columns, reference.columns
        shared = [name for name in current if name in baseline]
        return {"added": [name for name in current if name not in baseline],
                "removed": [name for name in baseline if name not in current],
                "changed": [{"column": name, "current": str(self._frame[name].dtype),
                             "reference": str(reference[name].dtype)}
                            for name in shared if self._frame[name].dtype != reference[name].dtype],
                "column_order_changed": shared != [name for name in baseline if name in current]}

    def suggest_column_renames(self, reference, *, sample_rows=1000, top_k=10):
        """Suggest renames between removed and added columns using sampled values."""
        from .reports import WorkflowReport

        reference = check_frame(reference)
        positive_int(sample_rows, "sample_rows")
        positive_int(top_k, "top_k")
        difference = self.schema_diff(reference)
        if not difference["removed"] or not difference["added"]:
            return WorkflowReport({**difference, "suggestions": []}, name="column_rename_suggestions")
        hints = reference.custom.discover_join_keys(self._frame, left_columns=difference["removed"],
                                                     right_columns=difference["added"],
                                                     sample_rows=sample_rows, top_k=top_k)
        suggestions = [{"from": item["left"], "to": item["right"], "score": item["score"],
                        "overlapping_sample_values": item["overlapping_values"],
                        "similar_name": item["similar_name"]} for item in hints["candidates"]]
        return WorkflowReport({**difference, "suggestions": suggestions}, name="column_rename_suggestions")

    def compare_rows(self, reference, keys, columns=None, *, rtol=0.0, atol=0.0):
        """Return inserted/deleted positions and changed cells matched by unique keys.

        Keys must be finite, non-null and unique on both sides. By default
        compare shared non-key columns; schema_diff handles unshared columns.
        Numeric tolerance is abs(current-reference) <= atol+rtol*abs(reference).
        """
        reference = check_frame(reference)
        real(rtol, "rtol", low=0)
        real(atol, "atol", low=0)
        keys = _paired_columns(self._frame, reference, keys)
        left_views = [column_view(self._frame, name) for name in keys]
        right_views = [column_view(reference, name) for name in keys]
        ensure_valid_keys(left_views)
        ensure_valid_keys(right_views)
        left_codes, right_codes = factor_keys([left_views, right_views])
        if (len(left_codes) and np.bincount(left_codes).max() > 1) or \
                (len(right_codes) and np.bincount(right_codes).max() > 1):
            raise ValueError("compare_rows requires unique keys on both sides")
        names = [name for name in self._frame.columns if name in reference.columns and name not in keys] if columns is None else columns
        names = _paired_columns(self._frame, reference, names, nonempty=False)
        left_values = [column_view(self._frame, name) for name in names]
        right_values = [column_view(reference, name) for name in names]
        n_codes = int(max(left_codes.max(initial=-1), right_codes.max(initial=-1))) + 1
        on_right = np.zeros(n_codes, dtype=bool)
        on_left = np.zeros(n_codes, dtype=bool)
        if len(right_codes):
            on_right[right_codes] = True
        if len(left_codes):
            on_left[left_codes] = True
        right_row = np.full(n_codes, -1, dtype=np.int64)
        if len(right_codes):
            right_row[right_codes] = np.arange(len(right_codes))
        inserted_rows = np.flatnonzero(~on_right[left_codes]) if len(left_codes) else np.empty(0, dtype=np.int64)
        deleted_rows = np.flatnonzero(~on_left[right_codes]) if len(right_codes) else np.empty(0, dtype=np.int64)
        matched_left = np.flatnonzero(on_right[left_codes]) if len(left_codes) else np.empty(0, dtype=np.int64)
        matched_right = right_row[left_codes[matched_left]] if len(matched_left) else np.empty(0, dtype=np.int64)
        unequal = [~paired_equal(left_values[i], right_values[i], matched_left, matched_right, rtol, atol)
                   for i in range(len(names))]
        inserted = [{"key": tuple(value_at(view, int(row)) for view in left_views), "row": int(row)}
                    for row in inserted_rows]
        deleted = [{"key": tuple(value_at(view, int(row)) for view in right_views), "row": int(row)}
                   for row in deleted_rows]
        changed = []
        any_unequal = np.zeros(len(matched_left), dtype=bool)
        for mask in unequal:
            any_unequal |= mask
        unchanged = int(len(matched_left) - any_unequal.sum())
        # Only rows with at least one difference need Python-level records.
        for offset in np.flatnonzero(any_unequal).tolist():
            row = int(matched_left[offset])
            baseline_row = int(matched_right[offset])
            diffs = [index for index, mask in enumerate(unequal) if mask[offset]]
            key = tuple(value_at(view, int(row)) for view in left_views)
            changed.extend({"key": key, "current_row": int(row), "reference_row": baseline_row,
                            "column": names[index], "before": value_at(right_values[index], baseline_row),
                            "after": value_at(left_values[index], int(row))} for index in diffs)
        return {"inserted": inserted, "deleted": deleted, "changed": changed, "unchanged_count": unchanged}

    def reconcile_totals(self, reference, by, columns, *, rtol=0.0, atol=0.0):
        """Compare finite grouped sums using reference-relative numeric tolerances.

        Nulls and infinities are excluded and valid counts are reported.
        All-invalid groups sum to zero; absent groups have total=None and fail.
        Integer sums use Python integers to avoid int64 overflow.
        """
        reference = check_frame(reference)
        real(rtol, "rtol", low=0)
        real(atol, "atol", low=0)
        by = _paired_columns(self._frame, reference, by)
        names = _paired_columns(self._frame, reference, columns)
        if set(by) & set(names):
            raise ValueError("Aggregate columns cannot be group keys")
        agroups, bgroups = groups(key_rows(self._frame, by)), groups(key_rows(reference, by))
        arrays = {name: (numeric(self._frame, name), numeric(reference, name)) for name in names}
        def total(pair, rows):
            if rows is None:
                return None, 0
            values, valid = pair
            clean = values[rows][valid[rows]].tolist()
            return (sum(clean) if values.dtype.kind in "iu" else math.fsum(clean)), len(clean)
        result = []
        for key in dict.fromkeys(list(bgroups) + list(agroups)):
            for name, (a, b) in arrays.items():
                current, acount = total(a, agroups.get(key))
                baseline, bcount = total(b, bgroups.get(key))
                result.append({"key": key, "column": name, "current_total": current, "reference_total": baseline,
                               "current_valid_count": acount, "reference_valid_count": bcount,
                               "difference": current - baseline if current is not None and baseline is not None else None,
                               "matched": current is not None and baseline is not None and _equal(current, baseline, rtol, atol)})
        return result

    def change_points(self, column, threshold, *, drift=0.0, min_segment=3):
        """Detect shifts with two-sided CUSUM in input row order (no time sorting).

        Fit the initial mean from min_segment rows. Accumulate deviations
        minus drift allowance; alarm at threshold, reset accumulators, and
        refit the mean from the latest min_segment values. Alarms are at least
        min_segment rows apart. threshold/drift use the column's units.
        This heuristic returns alarm rows, directions and scores, not p-values.
        """
        real(threshold, "threshold", low=0)
        real(drift, "drift", low=0)
        if threshold == 0:
            raise ValueError("threshold must be positive")
        positive_int(min_segment, "min_segment")
        values, _ = numeric(self._frame, column, finite=True)
        values = values.astype(float).tolist()
        if len(values) <= min_segment:
            return []
        baseline = math.fsum(v / min_segment for v in values[:min_segment])
        positive, negative, last_alarm, result = 0.0, 0.0, -min_segment, []
        for row in range(min_segment, len(values)):
            delta = values[row] - baseline
            positive = max(0.0, positive + delta - drift)
            negative = min(0.0, negative + delta + drift)
            if max(positive, -negative) >= threshold and row - last_alarm >= min_segment:
                result.append({"row": row, "direction": "up" if positive >= -negative else "down",
                               "score": max(positive, -negative), "baseline": baseline})
                baseline = math.fsum(v / min_segment for v in values[row - min_segment + 1:row + 1])
                positive, negative, last_alarm = 0.0, 0.0, row
        return result
