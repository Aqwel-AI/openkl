"""Chronological event and interval workflows using numeric time units."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
import math
from numbers import Integral

import numpy as np

from ._utils import (check_frame, columns, groups, key_rows, numeric, positive_int,
                     real, scalar_values, series)


def _times(frame, on):
    values, _ = numeric(frame, on, finite=True)
    return values.tolist()


def _event_groups(frame, by):
    return groups(key_rows(frame, by, allow_null=False)) if by is not None else {(): list(range(len(frame)))}


def _intervals(frame, names):
    names = columns(frame, names)
    if len(names) != 2:
        raise ValueError("Interval columns must be a start/end pair")
    starts, ends = [_times(frame, name) for name in names]
    if any(a > b for a, b in zip(starts, ends)):
        raise ValueError("Interval starts cannot exceed ends")
    return starts, ends


class EventFunctions:
    def session_summary(self, session, on, values=None):
        """Return event counts, start/end/duration and finite sums/means per session key."""
        keys = key_rows(self._frame, session, allow_null=False)
        times = _times(self._frame, on)
        names = [] if values is None else columns(self._frame, values)
        arrays = {name: numeric(self._frame, name) for name in names}
        result = []
        for key, rows in groups(keys).items():
            start, end = min(times[r] for r in rows), max(times[r] for r in rows)
            aggregates = {}
            for name, (data, valid) in arrays.items():
                clean = data[rows][valid[rows]].astype(np.float64)
                aggregates[name] = {"count": len(clean), "sum": math.fsum(clean.tolist()),
                                    "mean": math.fsum(v / len(clean) for v in clean) if clean.size else None}
            result.append({"key": key, "rows": rows, "event_count": len(rows),
                           "start": start, "end": end, "duration": end - start, "aggregates": aggregates})
        return result

    def event_gaps(self, on, by=None, *, name="event_gap"):
        """Return float64 gaps aligned to input rows; the first event per group is null.

        Sort chronologically within each group, stably for equal times. Input
        times and keys must be finite and non-null; times use caller units.
        """
        times = _times(self._frame, on)
        output = [None] * len(times)
        for rows in _event_groups(self._frame, by).values():
            ordered = sorted(rows, key=lambda row: times[row])
            for prev, row in zip(ordered, ordered[1:]):
                output[row] = times[row] - times[prev]
        return series(output, name)

    def funnel_report(self, event, on, steps, by, *, max_duration=None):
        """Measure an ordered event subsequence per entity, using its first start.

        Each event can satisfy one step. Equal-time events follow input order.
        The optional inclusive deadline is measured from the first step;
        failed attempts do not restart. Initial conversion uses all entities.
        Return per-step reach/conversion/mean transition time and entity traces.
        """
        if isinstance(steps, (str, bytes)):
            raise TypeError("steps must be a sequence of scalar event values")
        steps = [v.item() if isinstance(v, np.generic) else v for v in steps]
        if len(steps) < 2 or any(v is None for v in steps):
            raise ValueError("At least two non-null steps are required")
        for value in steps:
            if not isinstance(value, (str, int, float, bool)) or isinstance(value, float) and not math.isfinite(value):
                raise TypeError("steps must contain finite scalar event values")
        if max_duration is not None:
            real(max_duration, "max_duration", low=0)
        events, times = scalar_values(self._frame, event), _times(self._frame, on)
        counts = [0] * len(steps)
        elapsed = [[] for _ in steps]
        traces = []
        entity_groups = groups(key_rows(self._frame, by, allow_null=False))
        for key, rows in entity_groups.items():
            reached = []
            for row in sorted(rows, key=lambda r: times[r]):
                if reached and max_duration is not None and times[row] - times[reached[0]] > max_duration:
                    break
                index = len(reached)
                if events[row] is not None and events[row] == steps[index]:
                    counts[index] += 1
                    if reached:
                        elapsed[index].append(times[row] - times[reached[-1]])
                    reached.append(row)
                    if len(reached) == len(steps):
                        break
            traces.append({"key": key, "rows": reached, "completed": len(reached) == len(steps)})
        report = []
        for i, step in enumerate(steps):
            denominator = counts[i - 1] if i else len(entity_groups)
            report.append({"step": step, "reached": counts[i],
                           "conversion_from_previous": counts[i] / denominator if denominator else None,
                           "mean_elapsed_from_previous": sum(elapsed[i]) / len(elapsed[i]) if elapsed[i] else None})
        return {"steps": report, "entities": traces, "entity_count": len(entity_groups)}

    def cohort_retention(self, entity, on, period, *, origin=0, max_periods=12):
        """Return acquisition-cohort retention in fixed numeric time buckets.

        The first observed activity defines acquisition. period is positive;
        bucket=floor((time-origin)/period). Include offsets 0..max_periods-1
        only through the latest observed bucket, avoiding future zero rates.
        Each entity counts once per bucket. Missing/nonfinite inputs fail.
        """
        period = real(period, "period", low=0)
        if period == 0:
            raise ValueError("period must be positive")
        origin = real(origin, "origin")
        positive_int(max_periods, "max_periods")
        times = _times(self._frame, on)
        integer_units = isinstance(period, Integral) and isinstance(origin, Integral)
        buckets = [(t - origin) // period if integer_units and isinstance(t, Integral)
                   else math.floor((t - origin) / period) for t in times]
        entity_groups = groups(key_rows(self._frame, entity, allow_null=False))
        cohort_sizes, activity = defaultdict(int), defaultdict(int)
        for rows in entity_groups.values():
            seen = {buckets[r] for r in rows}
            acquisition = min(seen)
            cohort_sizes[acquisition] += 1
            for bucket in seen:
                activity[(acquisition, bucket - acquisition)] += 1
        latest = max(buckets) if buckets else None
        return [{"cohort": cohort, "period": offset, "cohort_size": size,
                 "active": activity[(cohort, offset)], "retention": activity[(cohort, offset)] / size}
                for cohort, size in sorted(cohort_sizes.items())
                for offset in range(min(max_periods, latest - cohort + 1))]

    def interval_join(self, right, left_on=("start", "end"), right_on=None, *,
                      by=None, closed="left", how="inner", max_pairs=100000):
        """Return positional overlap matches, bounded by max_pairs.

        closed='left' uses [start,end) (zero-length intervals never match);
        'both' includes endpoint contact. how='left' includes unmatched rows
        with right_row=None. by uses identically named, non-null scalar keys.
        This eager CPU implementation scans candidates, not a native index.
        """
        right = check_frame(right)
        if closed not in {"left", "both"} or how not in {"inner", "left"}:
            raise ValueError("closed must be left/both and how must be inner/left")
        positive_int(max_pairs, "max_pairs")
        starts, ends = _intervals(self._frame, left_on)
        rstarts, rends = _intervals(right, left_on if right_on is None else right_on)
        left_keys = key_rows(self._frame, by, allow_null=False) if by is not None else [()] * len(starts)
        right_groups = _event_groups(right, by)
        indexed = {}
        for key, rows in right_groups.items():
            ordered = sorted(rows, key=lambda r: rstarts[r])
            indexed[key] = ([rstarts[r] for r in ordered], ordered)
        result = []
        def append(match):
            if len(result) >= max_pairs:
                raise ValueError("interval_join exceeded max_pairs; narrow inputs or increase the limit")
            result.append(match)
        for row, (start, end) in enumerate(zip(starts, ends)):
            matched = False
            rtimes, candidates = indexed.get(left_keys[row], ([], []))
            limit = (bisect_right if closed == "both" else bisect_left)(rtimes, end)
            for other in candidates[:limit]:
                lo, hi = max(start, rstarts[other]), min(end, rends[other])
                if lo < hi or closed == "both" and lo == hi:
                    append({"left_row": row, "right_row": other, "overlap_start": lo,
                            "overlap_end": hi, "overlap_duration": hi - lo})
                    matched = True
            if not matched and how == "left":
                append({"left_row": row, "right_row": None, "overlap_start": None,
                        "overlap_end": None, "overlap_duration": None})
        return result

    def interval_coverage(self, start, end, *, by=None, window=None):
        """Union duration, duration with >=2 active intervals, and uncovered gaps.

        Intervals are [start,end). Optionally clip to a finite (start,end)
        window; otherwise use each group's observed extent. Return one report
        per key, including coverage_rate (None for a zero-length extent).
        """
        starts, ends = _intervals(self._frame, [start, end])
        if window is not None:
            if len(window) != 2:
                raise ValueError("window must be a start/end pair")
            lo, hi = [real(v, "window boundary") for v in window]
            if lo > hi:
                raise ValueError("window start cannot exceed end")
        result = []
        for key, rows in _event_groups(self._frame, by).items():
            if window is None:
                if not rows:
                    continue
                lo, hi = min(starts[r] for r in rows), max(ends[r] for r in rows)
            events = defaultdict(int, {lo: 0, hi: 0})
            for row in rows:
                a, b = max(starts[row], lo), min(ends[row], hi)
                if a < b:
                    events[a] += 1
                    events[b] -= 1
            covered, overlap, active, previous, gaps = 0, 0, 0, lo, []
            for point, delta in sorted(events.items()):
                duration = point - previous
                if active:
                    covered += duration
                elif duration:
                    if gaps and gaps[-1][1] == previous:
                        gaps[-1] = (gaps[-1][0], point)
                    else:
                        gaps.append((previous, point))
                if active >= 2:
                    overlap += duration
                active += delta
                previous = point
            result.append({"key": key, "window": (lo, hi), "covered_duration": covered,
                           "overlap_duration": overlap, "gaps": gaps,
                           "coverage_rate": covered / (hi - lo) if hi > lo else None})
        return result
