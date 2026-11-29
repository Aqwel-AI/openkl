"""Reproducible dataset partitions and descriptive ML-data warning reports."""

from bisect import bisect_left, bisect_right
from numbers import Integral

import numpy as np

from ._utils import (check_frame, columns as select_columns, fraction_split,
                     gather, hash_fraction, key_rows, numeric, positive_int,
                     real, scalar_values, split_result)
from .reports import WorkflowReport


def _seed(value):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError("seed must be an integer")
    return int(value)


def _time_partitions(frame, on, cutoffs):
    if isinstance(cutoffs, (str, bytes)):
        raise TypeError("cutoffs must be a sequence of numbers")
    cutoffs = [real(v, "cutoff") for v in cutoffs]
    if not cutoffs or any(a >= b for a, b in zip(cutoffs, cutoffs[1:])):
        raise ValueError("cutoffs must be nonempty and strictly increasing")
    times, _ = numeric(frame, on, finite=True)
    times = times.tolist()
    parts = [[] for _ in range(len(cutoffs) + 1)]
    for row, time in enumerate(times):
        parts[bisect_right(cutoffs, time)].append(row)
    return times, cutoffs, parts


class FeatureFunctions:
    def label_event_window(self, events, *, by, on, event_time, window, observed_until):
        """Label whether each entity had an event in (time, time + window].

        Times, window, and the observation cutoff use the same numeric unit.
        Absent events are false only when the full window was observed.
        Observed positives remain true even in a partially observed window.
        """
        events = check_frame(events)
        window = real(window, "window", low=0)
        if window == 0:
            raise ValueError("window must be positive")
        observed_until = real(observed_until, "observed_until")
        names = select_columns(self._frame, by)
        select_columns(events, names)
        if any(str(self._frame[name].dtype) != str(events[name].dtype) for name in names):
            raise TypeError("Entity key dtypes must match")
        keys = key_rows(self._frame, names, allow_null=False, precise_time=True)
        event_keys = key_rows(events, names, allow_null=False, precise_time=True)
        times, _ = numeric(self._frame, on, finite=True)
        history, _ = numeric(events, event_time, finite=True)
        timeline = {}
        for key, time in zip(event_keys, history.tolist()):
            if time <= observed_until:
                timeline.setdefault(key, []).append(time)
        for timestamps in timeline.values():
            timestamps.sort()
        labels, incomplete, next_events = [], [], []
        for row, (key, time) in enumerate(zip(keys, times.tolist())):
            end = real(time + window, "window end")
            timestamps = timeline.get(key, ())
            position = bisect_right(timestamps, time)
            matched = position < len(timestamps) and timestamps[position] <= end
            partial = end > observed_until
            if partial:
                incomplete.append(row)
            labels.append(True if matched else None if partial else False)
            next_events.append(timestamps[position] if matched else None)
        return WorkflowReport({"labels": labels, "incomplete_rows": incomplete,
                               "first_matching_event": next_events}, name="event_window_labels")

    def rolling_time_splits(self, on, *, first_test, count, test_window, step,
                            gap=0, train_window=None, min_train=1, min_test=1):
        """Return fixed-count sequential backtest splits as original row positions.

        Training covers times before test_start - gap. A train_window makes
        training bounded instead of expanding. All boundaries are half-open.
        Splits with fewer than min_train or min_test rows are reported as skipped.
        """
        first_test = real(first_test, "first_test")
        count = positive_int(count, "count")
        test_window, step = real(test_window, "test_window", low=0), real(step, "step", low=0)
        gap = real(gap, "gap", low=0)
        if train_window is not None:
            train_window = real(train_window, "train_window", low=0)
        if test_window == 0 or step == 0 or train_window == 0:
            raise ValueError("Windows and step must be positive")
        positive_int(min_train, "min_train", zero=True)
        positive_int(min_test, "min_test", zero=True)
        values, _ = numeric(self._frame, on, finite=True)
        times = values.tolist()
        order = sorted(range(len(times)), key=times.__getitem__)
        sorted_times = [times[i] for i in order]
        splits, skipped = [], []
        for index in range(count):
            test_start = real(first_test + index * step, "test start")
            train_end = real(test_start - gap, "train end")
            test_end = real(test_start + test_window, "test end")
            train_start = None if train_window is None else real(train_end - train_window, "train start")
            train_from = bisect_left(sorted_times, train_start) if train_start is not None else 0
            train_to = bisect_left(sorted_times, train_end)
            test_from = bisect_left(sorted_times, test_start)
            test_to = bisect_left(sorted_times, test_end)
            period = {"train_start": train_start, "train_end": train_end,
                      "test_start": test_start, "test_end": test_end}
            if train_to - train_from < min_train or test_to - test_from < min_test:
                skipped.append({**period, "train_rows": train_to - train_from, "test_rows": test_to - test_from})
            else:
                splits.append({**period, "train_positions": order[train_from:train_to],
                               "test_positions": order[test_from:test_to]})
        return WorkflowReport({"splits": splits, "skipped": skipped}, name="backtest_splits")

    def leakage_report(self, other, *, entity=None, on=None, row_columns=None, max_examples=20):
        """Flag shared entities, identical rows and overlapping observed time ranges.

        Duplicate overlap counts distinct shared row signatures, with nulls
        equal. Default row_columns are all shared columns. Time range overlap
        is a coarse warning, not proof of target leakage. Examples are capped;
        counts are exact. Entity keys/times must be finite and non-null.
        """
        other = check_frame(other)
        positive_int(max_examples, "max_examples", zero=True)
        report = {"entity_overlap_count": None, "entity_examples": [], "duplicate_row_overlap_count": None,
                  "duplicate_examples": [], "time_overlap": None, "warnings": []}
        if entity is not None:
            a, b = key_rows(self._frame, entity, allow_null=False), set(key_rows(other, entity, allow_null=False))
            shared = list(dict.fromkeys(key for key in a if key in b))
            report["entity_overlap_count"] = len(shared)
            report["entity_examples"] = shared[:max_examples]
            if shared:
                report["warnings"].append("shared_entities")
        if row_columns is None:
            row_columns = [name for name in self._frame.columns if name in other.columns]
        names = select_columns(self._frame, row_columns, nonempty=False)
        select_columns(other, names, nonempty=False)
        if names:
            a, b = key_rows(self._frame, names), set(key_rows(other, names))
            shared = list(dict.fromkeys(key for key in a if key in b))
            report["duplicate_row_overlap_count"] = len(shared)
            report["duplicate_examples"] = shared[:max_examples]
            if shared:
                report["warnings"].append("duplicate_rows")
        if on is not None:
            a, _ = numeric(self._frame, on, finite=True)
            b, _ = numeric(other, on, finite=True)
            if len(a) and len(b):
                start, end = max(min(a.tolist()), min(b.tolist())), min(max(a.tolist()), max(b.tolist()))
                if start <= end:
                    report["time_overlap"] = {"start": start, "end": end}
                    report["warnings"].append("overlapping_time_ranges")
        return report

    def group_split(self, by, fractions=(0.7, 0.2, 0.1), *, seed=0):
        """Hash each entity into one partition; return frames and original positions.

        Fractions sum to one; assignments are approximate, not exact quotas.
        Equal keys stay together and assignments do not depend on row order.
        Keys must be finite/non-null. Hashing uses tagged scalar values and
        SHA-256, avoiding Python's process-randomized hash.
        """
        seed = _seed(seed)
        boundaries = fraction_split(fractions)
        parts = [[] for _ in boundaries]
        for row, key in enumerate(key_rows(self._frame, by, allow_null=False)):
            index = int(np.searchsorted(boundaries, hash_fraction(key, seed), side="right"))
            parts[index].append(row)
        result = split_result(self._frame, parts)
        result["parameters"] = {"fractions": np.diff(np.r_[0, boundaries]).tolist(), "seed": seed}
        return result

    def time_split(self, on, cutoffs):
        """Partition finite numeric times; a cutoff-equal event goes to the later partition.

        Cutoffs must be strictly increasing. Returned frames and position
        arrays preserve input order within each partition.
        """
        _, cutoffs, parts = _time_partitions(self._frame, on, cutoffs)
        result = split_result(self._frame, parts)
        result["parameters"] = {"cutoffs": cutoffs}
        return result

    def purged_time_split(self, on, label_end, cutoffs, *, embargo=0):
        """Chronological split with closed label intervals and a post-cutoff embargo.

        Drop rows whose label_end reaches/crosses their partition's next
        cutoff. Drop events in [cutoff,cutoff+embargo) from later partitions.
        label_end must be finite and >= event time. Return excluded positions
        with reasons in addition to data/positions. Times use caller units.
        """
        embargo = real(embargo, "embargo", low=0)
        times, cutoffs, parts = _time_partitions(self._frame, on, cutoffs)
        ends, _ = numeric(self._frame, label_end, finite=True)
        ends = ends.tolist()
        if any(end < time for time, end in zip(times, ends)):
            raise ValueError("label_end cannot precede event time")
        kept, excluded = [], []
        for index, rows in enumerate(parts):
            selected = []
            for row in rows:
                reasons = []
                if index < len(cutoffs) and ends[row] >= cutoffs[index]:
                    reasons.append("label_overlap")
                if index and times[row] < cutoffs[index - 1] + embargo:
                    reasons.append("embargo")
                if reasons:
                    excluded.append({"row": row, "reasons": reasons})
                else:
                    selected.append(row)
            kept.append(selected)
        result = split_result(self._frame, kept)
        result.update(excluded=sorted(excluded, key=lambda item: item["row"]),
                      parameters={"cutoffs": cutoffs, "embargo": embargo})
        return result

    def sample_by_hash(self, keys, fraction=0.1, *, seed=0):
        """Sample by stable key hash, preserving equal-key membership and input order.

        fraction is in [0,1], not an exact row quota. Same keys/seed/fraction
        give the same membership across input ordering and process restarts.
        """
        real(fraction, "fraction", low=0, high=1)
        seed = _seed(seed)
        selected = [row for row, key in enumerate(key_rows(self._frame, keys, allow_null=False))
                    if hash_fraction(key, seed) < fraction]
        positions = np.asarray(selected, dtype=np.int64)
        return {"data": gather(self._frame, positions), "positions": positions,
                "parameters": {"fraction": fraction, "seed": seed}}

    def feature_health(self, columns=None, *, missing_threshold=0.5, correlation_threshold=0.98,
                       identifier_threshold=0.98, identifier_min_count=20, min_pair_count=3):
        """Flag constant, mostly-missing, near-identifier and correlated features.

        Identifier ratio uses distinct/non-null count and a minimum sample
        count. Pearson correlations use pairwise finite numeric observations;
        constant pairs are skipped. Results are descriptive review prompts,
        not automatic feature selection. Numeric calculations use float64.
        """
        for value, name in ((missing_threshold, "missing_threshold"),
                            (correlation_threshold, "correlation_threshold"),
                            (identifier_threshold, "identifier_threshold")):
            real(value, name, low=0, high=1)
        positive_int(identifier_min_count, "identifier_min_count")
        positive_int(min_pair_count, "min_pair_count")
        if min_pair_count < 2:
            raise ValueError("min_pair_count must be at least two")
        names = select_columns(self._frame, columns, nonempty=False)
        report, arrays = {}, {}
        for name in names:
            values = scalar_values(self._frame, name)
            present = [v for v in values if v is not None]
            distinct = len(set(present))
            missing = 1 - len(present) / len(values) if values else None
            ratio = distinct / len(present) if present else None
            flags = []
            if present and distinct == 1:
                flags.append("constant")
            if missing is not None and missing >= missing_threshold:
                flags.append("mostly_missing")
            if len(present) >= identifier_min_count and ratio >= identifier_threshold:
                flags.append("near_identifier")
            report[name] = {"missing_rate": missing, "distinct_ratio": ratio, "flags": flags}
            arr = np.asarray(self._frame[name].to_numpy())
            if arr.ndim == 1 and arr.dtype.kind in "iuf":
                arrays[name] = numeric(self._frame, name)
        pairs = []
        numeric_names = list(arrays)
        for i, left in enumerate(numeric_names):
            for right in numeric_names[i + 1:]:
                a, av = arrays[left]
                b, bv = arrays[right]
                valid = av & bv
                count = int(valid.sum())
                if count < min_pair_count:
                    continue
                x, y = a[valid].astype(np.float64), b[valid].astype(np.float64)
                # Scale before centering to avoid overflow for large magnitudes.
                x, y = x / (max(abs(x)) or 1), y / (max(abs(y)) or 1)
                x, y = x - x.mean(), y - y.mean()
                norm = np.linalg.norm(x) * np.linalg.norm(y)
                if norm:
                    corr = float(np.clip(np.dot(x, y) / norm, -1, 1))
                    if 1 - abs(corr) <= 4 * np.finfo(np.float64).eps:
                        corr = 1.0 if corr > 0 else -1.0
                    if abs(corr) >= correlation_threshold:
                        pairs.append({"left": left, "right": right, "correlation": corr, "count": count})
        return {"columns": report, "correlated_pairs": pairs}
