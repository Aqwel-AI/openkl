"""Feature joins that respect event time and when the data became available."""

from collections import Counter
from collections.abc import Mapping

import numpy as np

from ._utils import check_frame, column_view, columns, key_rows, real, require_scalar
from .reports import WorkflowReport


def _times(frame, name):
    view = column_view(frame, name)
    values = view.values
    kind = values.dtype.kind
    if kind not in "iufM":
        raise TypeError("Time columns must be numeric or datetime64")
    if view.nulls.any() or not np.isfinite(values).all():
        raise ValueError("Time columns must be finite and non-null")
    if kind == "M":
        # Compare datetime scalars directly, preserving each input's resolution.
        return values, True
    return values.tolist(), False


def _age_limit(value, dates):
    if dates:
        if not isinstance(value, np.timedelta64) or np.isnat(value):
            raise TypeError("Datetime age limits must be finite numpy timedelta64 values")
        if np.datetime_data(value.dtype)[0] in {"Y", "M"}:
            raise ValueError("Use fixed-duration age limits")
        ns = value.astype("timedelta64[ns]")
        if ns < np.timedelta64(0, "ns") or ns.astype(value.dtype) != value:
            raise ValueError("Age limit must be nonnegative and representable in nanoseconds")
        return int(ns.astype(np.int64))
    real(value, "max_age", low=0)
    return value


class HistoricalFunctions:
    def join_historical(self, features, *, by, cutoff, event_time, available_at,
                        feature_columns, prefix="feature_", max_age=None):
        """Join the latest eligible feature row onto each prediction row.

        Both the event time and availability time must be at or before the
        cutoff. Ties prefer later availability, then later input position.
        Set max_age to a mapping from feature name to maximum event age.
        Expired values are null. The report distinguishes late rows, missing
        history, expired values, and null inputs. Positions refer to features.
        """
        from ... import _openkl
        from ...core.dataframe import DataFrame
        from ...core.series import Series

        frame = self._frame
        features = check_frame(features)
        keys = columns(frame, by)
        columns(features, keys)
        if any(str(frame[k].dtype) != str(features[k].dtype) for k in keys):
            raise TypeError("Entity key dtypes must match")
        left_keys = key_rows(frame, keys, allow_null=False, precise_time=True)
        right_keys = key_rows(features, keys, allow_null=False, precise_time=True)
        cutoffs, cut_dates = _times(frame, cutoff)
        events, event_dates = _times(features, event_time)
        availability, available_dates = _times(features, available_at)
        if not cut_dates == event_dates == available_dates:
            raise TypeError("Use numeric times throughout or datetime64 throughout")
        names = columns(features, feature_columns)
        if max_age is not None and (not isinstance(max_age, Mapping) or max_age.keys() - set(names)):
            raise ValueError("max_age must map selected feature names to age limits")
        limits = {name: _age_limit(value, cut_dates) for name, value in (max_age or {}).items()}
        if not isinstance(prefix, str):
            raise TypeError("Prefix must be a string")
        if any(prefix + name in frame.columns for name in names):
            raise ValueError("Feature output names collide with prediction columns")
        if not getattr(_openkl, "_gather_preserves_nulls", False):
            raise RuntimeError("Historical join requires the rebuilt null-preserving native extension")
        for name in names:
            require_scalar(features, name)

        pending = sorted(range(len(features)), key=lambda i: max(events[i], availability[i]))
        event_order = sorted(range(len(features)), key=events.__getitem__)
        ranks = list(zip(events, availability, range(len(features))))
        latest = {}
        positions = np.full(len(frame), -1, dtype=np.int64)
        seen, eligible = Counter(), Counter()
        late = np.zeros(len(frame), dtype=bool)
        cursor = event_cursor = 0
        for row in sorted(range(len(frame)), key=cutoffs.__getitem__):
            while event_cursor < len(event_order) and events[event_order[event_cursor]] <= cutoffs[row]:
                seen[right_keys[event_order[event_cursor]]] += 1
                event_cursor += 1
            while cursor < len(pending):
                index = pending[cursor]
                if max(events[index], availability[index]) > cutoffs[row]:
                    break
                key = right_keys[index]
                eligible[key] += 1
                rank = ranks[index]
                if key not in latest or rank > latest[key]:
                    latest[key] = rank
                cursor += 1
            entity = left_keys[row]
            late[row] = seen[entity] > eligible[entity]
            if entity in latest:
                positions[row] = latest[entity][2]

        ages = {}
        if limits:
            matched = np.flatnonzero(positions >= 0)
            for row in matched:
                observed, cutoff_time = events[positions[row]], cutoffs[row]
                if cut_dates:
                    observed = int(observed.astype("datetime64[ns]").astype(np.int64))
                    cutoff_time = int(cutoff_time.astype("datetime64[ns]").astype(np.int64))
                ages[row] = cutoff_time - observed
        data = {name: frame[name] for name in frame.columns}
        audits = {}
        for name in names:
            output = prefix + name
            selected = positions.copy()
            expired = [row for row, age in ages.items() if name in limits and age > limits[name]]
            selected[expired] = -1
            data[output] = Series(_openkl.take(features[name]._col, selected.astype(np.uint64)), name=output)
            missing_values = np.asarray(data[output].is_null().to_numpy(), dtype=bool) & (selected >= 0)
            audits[name] = {"expired_rows": expired, "null_input_rows": np.flatnonzero(missing_values)}
        return WorkflowReport({"data": DataFrame(data), "feature_positions": positions,
                               "unmatched_rows": np.flatnonzero(positions < 0),
                               "late_candidate_rows": np.flatnonzero(late),
                               "missing_history_rows": np.flatnonzero((positions < 0) & ~late),
                               "feature_audit": audits}, name="historical_join")
