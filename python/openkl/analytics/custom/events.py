"""Chronological event and interval workflows using numeric time units."""

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import math
from numbers import Integral

import numpy as np

from ._utils import (check_frame, columns, groups, key_rows, numeric, positive_int,
                     real, scalar_values, series)
from .reports import WorkflowReport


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


def _bucket(time, period, origin):
    return ((time - origin) // period if all(isinstance(x, Integral) for x in (time, period, origin))
            else math.floor((time - origin) / period))


def _cohort_counts(keys, times, period, origin, cutoff=None):
    entity_buckets = defaultdict(set)
    for key, time in zip(keys, times):
        if cutoff is None or time < cutoff:
            entity_buckets[key].add(_bucket(time, period, origin))
    sizes, active = Counter(), Counter()
    latest = None
    for seen in entity_buckets.values():
        cohort = min(seen)
        size_end = max(seen)
        sizes[cohort] += 1
        active.update((cohort, bucket - cohort) for bucket in seen)
        latest = size_end if latest is None else max(latest, size_end)
    return sizes, active, latest


class EventFunctions:
    def match_event_sequences(self, event, on, sequence, *, by, within=None):
        """Find non-overlapping ordered event sequences per entity.

        Each requested event consumes the next matching event; intervening
        events are allowed. A time limit is measured from the first event.
        """
        frame = self._frame
        if not isinstance(sequence, (list, tuple)) or len(sequence) < 2 or any(v is None for v in sequence):
            raise ValueError("sequence must contain at least two event labels")
        limit = None if within is None else real(within, "within", low=0)
        labels, times = scalar_values(frame, event), _times(frame, on)
        keys = key_rows(frame, by, allow_null=False)
        groups = defaultdict(list)
        for i, (key, time) in enumerate(zip(keys, times)):
            groups[key].append((time, i, labels[i]))
        matches = []
        for key, rows in groups.items():
            rows.sort()
            cursor = 0
            while cursor < len(rows):
                first = next((i for i in range(cursor, len(rows)) if rows[i][2] == sequence[0]), None)
                if first is None:
                    break
                positions = [first]
                last = first
                for wanted in sequence[1:]:
                    found = next((i for i in range(last + 1, len(rows)) if rows[i][2] == wanted and
                                  (limit is None or rows[i][0] - rows[first][0] <= limit)), None)
                    if found is None:
                        break
                    positions.append(found); last = found
                if len(positions) == len(sequence):
                    matches.append({"entity": key, "rows": [rows[i][1] for i in positions],
                                    "times": [rows[i][0] for i in positions],
                                    "duration": rows[last][0] - rows[first][0]})
                    cursor = last + 1
                else:
                    cursor = first + 1
        return WorkflowReport({"sequence": list(sequence), "matches": matches,
                               "count": len(matches), "within": limit}, name="event_sequences")

    def correct_late_events(self, incoming, *, on, window, by=None, origin=0):
        """Recompute event counts for touched fixed windows after late arrivals."""
        incoming = check_frame(incoming)
        window, origin = real(window, "window", low=0), real(origin, "origin")
        if window == 0:
            raise ValueError("window must be positive")
        names = [] if by is None else columns(self._frame, by)
        columns(incoming, names, nonempty=False)
        for name in names:
            if str(self._frame[name].dtype) != str(incoming[name].dtype):
                raise TypeError("Group key dtypes must match")
        times0, times1 = _times(self._frame, on), _times(incoming, on)
        keys0 = key_rows(self._frame, names, allow_null=False) if names else [()] * len(times0)
        keys1 = key_rows(incoming, names, allow_null=False) if names else [()] * len(times1)
        all_rows = [(k, t) for k, t in zip(keys0, times0)] + [(k, t) for k, t in zip(keys1, times1)]
        counts = Counter((key, _bucket(t, window, origin)) for key, t in all_rows)
        touched = sorted({(_bucket(t, window, origin), key) for key, t in zip(keys1, times1)}, key=repr)
        return WorkflowReport({"updated_windows": [{"window_start": bucket * window + origin,
                    "group": key, "event_count": counts[(key, bucket)]} for bucket, key in touched],
                    "incoming_events": len(times1)}, name="late_event_correction")

    def seasonal_baseline(self, on, value, *, season_length, current_period, baseline_periods=4, threshold=3.0):
        """Compare time slots in one numeric period with preceding seasonal periods."""
        season_length = real(season_length, "season_length", low=0)
        if season_length == 0:
            raise ValueError("season_length must be positive")
        baseline_periods = positive_int(baseline_periods, "baseline_periods")
        threshold = real(threshold, "threshold", low=0)
        times, _ = numeric(self._frame, on, finite=True)
        values, valid = numeric(self._frame, value)
        current_period = int(current_period)
        slots = defaultdict(lambda: defaultdict(list))
        for t, val, ok in zip(times.tolist(), values.tolist(), valid.tolist()):
            period = int(np.floor(t / season_length))
            if ok:
                slots[period][t - period * season_length].append(val)
        result = []
        for slot, now in sorted(slots[current_period].items()):
            baseline = [x for p in range(current_period - baseline_periods, current_period)
                        for x in slots[p].get(slot, [])]
            if not baseline:
                result.append({"slot": slot, "observed": float(np.mean(now)), "baseline": None, "deviation": None, "alert": None})
                continue
            mean, std = float(np.mean(baseline)), float(np.std(baseline))
            observed = float(np.mean(now))
            deviation = (observed - mean) / std if std else (0.0 if observed == mean else float("inf"))
            result.append({"slot": slot, "observed": observed, "baseline": mean,
                           "deviation": deviation, "alert": abs(deviation) >= threshold})
        return WorkflowReport({"current_period": current_period, "slots": result}, name="seasonal_baseline")

    def inspect_sessions(self, on, gap, *, by=None, alternative_gap=None):
        """Show per-row session boundaries and compare them to an optional second gap."""
        frame = self._frame
        ids = frame.sessionize(on, gap, by=by).to_list()
        alternative = (None if alternative_gap is None
                       else frame.sessionize(on, alternative_gap, by=by).to_list())
        times = _times(frame, on)
        rows = [None] * len(frame)
        changed = []
        for key, positions in _event_groups(frame, by).items():
            previous = None
            for row in sorted(positions, key=times.__getitem__):
                boundary = previous is None or ids[row] != ids[previous]
                reason = "first_event" if previous is None else "gap_exceeded" if boundary else "continuation"
                evidence = {"row": row, "group": key, "session_id": ids[row], "starts_session": boundary,
                            "gap": None if previous is None else times[row] - times[previous],
                            "previous_row": previous, "reason": reason}
                if alternative is not None:
                    alt_boundary = previous is None or alternative[row] != alternative[previous]
                    evidence["alternative_session_id"] = alternative[row]
                    evidence["starts_alternative_session"] = alt_boundary
                    if boundary != alt_boundary:
                        changed.append(row)
                rows[row] = evidence
                previous = row
        return WorkflowReport({"events": rows, "sessions": len(set(ids)), "gap": gap,
                               "alternative_sessions": None if alternative is None else len(set(alternative)),
                               "alternative_gap": alternative_gap, "changed_boundary_rows": sorted(changed)},
                              name="session_boundaries")

    def time_in_state(self, state, on, *, by=None, observed_until=None):
        """Measure how long each entity spends in each state.

        Times are finite numbers in caller units. Repeated consecutive states
        form one interval. The last interval stays open, with a duration only
        when observed_until supplies its observation boundary.
        """
        frame = self._frame
        times = _times(frame, on)
        states = scalar_values(frame, state)
        if any(value is None or isinstance(value, (int, float)) and not math.isfinite(value) for value in states):
            raise ValueError("States must be non-null and finite")
        if observed_until is not None:
            observed_until = real(observed_until, "observed_until")
            if any(time > observed_until for time in times):
                raise ValueError("Observation boundary precedes an event")
        intervals = []
        summary = defaultdict(list)
        open_counts = Counter()
        for key, rows in _event_groups(frame, by).items():
            transitions = []
            for row in sorted(rows, key=times.__getitem__):
                if not transitions or states[transitions[-1]] != states[row]:
                    transitions.append(row)
            for index, row in enumerate(transitions):
                open_interval = index == len(transitions) - 1
                stop = observed_until if open_interval else times[transitions[index + 1]]
                duration = None if stop is None else real(stop - times[row], "interval duration", low=0)
                intervals.append({"group": key, "state": states[row], "start": times[row], "end": stop,
                                  "duration": duration, "open": open_interval, "source_row": row})
                group = (key, states[row])
                parts = summary[group]
                if duration is not None:
                    parts.append(duration)
                if open_interval:
                    open_counts[group] += 1
        return WorkflowReport({"intervals": intervals, "totals": [
            {"group": key, "state": label, "duration": (sum(parts) if all(isinstance(x, Integral) for x in parts)
                                                       else math.fsum(parts)),
             "measured_intervals": len(parts), "open_intervals": open_counts[key, label]}
            for (key, label), parts in summary.items()
        ]}, name="time_in_state")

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
        keys = key_rows(self._frame, entity, allow_null=False)
        cohort_sizes, activity, latest = _cohort_counts(keys, _times(self._frame, on), period, origin)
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

    def compare_cohorts(self, entity, on, period, *, observed_until, origin=0, max_periods=12,
                        cohorts=None, max_rows=1_000_000):
        """Compare cohorts by age, marking incomplete or future observation buckets.

        observed_until is an exclusive coverage boundary. Fully covered
        buckets with no activity are zero. Partial and unobserved buckets
        have no reported rate. Cohorts are defined by first observed activity.
        """
        period = real(period, "period", low=0)
        if not period:
            raise ValueError("period must be positive")
        origin = real(origin, "origin")
        cutoff = real(observed_until, "observed_until")
        max_periods = positive_int(max_periods, "max_periods")
        max_rows = positive_int(max_rows, "max_rows", zero=True)
        integral = all(isinstance(x, Integral) for x in (period, origin, cutoff))
        if integral:
            upper, remainder = divmod(cutoff - origin, period)
            partial = bool(remainder)
        else:
            position = (cutoff - origin) / period
            upper = math.floor(position)
            partial = cutoff > origin + upper * period

        keys = key_rows(self._frame, entity, allow_null=False, precise_time=True)
        sizes, active, _ = _cohort_counts(keys, _times(self._frame, on), period, origin, cutoff=cutoff)
        chosen = sorted(sizes) if cohorts is None else list(cohorts)
        if len(set(chosen)) != len(chosen) or set(chosen) - sizes.keys():
            raise ValueError("Choose distinct cohorts present before the cutoff")
        if len(chosen) * max_periods > max_rows:
            raise ValueError("Cohort comparison exceeds max_rows")
        rows = []
        for cohort in chosen:
            for offset in range(max_periods):
                bucket = cohort + offset
                status = "covered" if bucket < upper else "partial" if bucket == upper and partial else "unobserved"
                count = active.get((cohort, offset), 0) if status == "covered" else None
                rows.append({"cohort": cohort, "period": offset, "cohort_size": sizes[cohort],
                             "active": count, "retention": None if count is None else count / sizes[cohort],
                             "coverage": status})
        return WorkflowReport({"retention": rows, "observed_until": cutoff}, name="cohort_comparison")

    def flexible_funnel(self, event, on, paths, *, by, within=None):
        """Find the first completed path per entity, with optional and alternative steps.

        Each path is a sequence of scalar event labels or step mappings
        {"events": [...], "optional": True}. Endpoints are required. An event
        may satisfy one step within a path. A later start may retry a path
        when an earlier attempt can no longer meet the time window.
        """
        from collections.abc import Mapping

        if not isinstance(paths, Mapping) or not paths or len(paths) > 64:
            raise ValueError("Pass up to 64 named funnel paths")
        if within is not None:
            within = real(within, "within", low=0)
        compiled = []
        for name, steps in paths.items():
            if not isinstance(name, str) or not name or not isinstance(steps, (list, tuple)) or not 2 <= len(steps) <= 64:
                raise ValueError("Each path needs a name and between two and 64 steps")
            plan = []
            for step in steps:
                if isinstance(step, Mapping):
                    labels = step.get("events")
                    optional = step.get("optional", False)
                    if (set(step) - {"events", "optional"} or not isinstance(optional, bool)
                            or not isinstance(labels, (list, tuple)) or not labels):
                        raise ValueError("Use {'events': [...], 'optional': bool} for a step")
                else:
                    labels, optional = [step], False
                if any(not isinstance(label, (str, bool, int, float)) or
                       isinstance(label, float) and not math.isfinite(label) for label in labels):
                    raise ValueError("Funnel labels must be finite scalar values")
                plan.append((frozenset(labels), optional))
            if plan[0][1] or plan[-1][1]:
                raise ValueError("Funnel start and finish must be required")
            compiled.append((name, plan))

        def advance(states, target, trace, plan):
            # A later start at the same step leaves at least as much time to
            # finish. For equal starts, retain the trace with most evidence.
            while True:
                current = states.get(target)
                if current is None or (trace[0], len(trace[1])) > (current[0], len(current[1])):
                    states[target] = trace
                if target == len(plan) or not plan[target][1]:
                    break
                target += 1

        times = _times(self._frame, on)
        events = scalar_values(self._frame, event)
        outcomes, completions = [], Counter()
        for key, positions in _event_groups(self._frame, by).items():
            states = [{} for _ in compiled]
            completion = None
            for row in sorted(positions, key=times.__getitem__):
                time, label = times[row], events[row]
                for i, (name, plan) in enumerate(compiled):
                    frontier = states[i]
                    if within is not None:
                        frontier = {step: trace for step, trace in frontier.items() if time - trace[0] <= within}
                    progressed = frontier.copy()
                    for step, (start, evidence) in frontier.items():
                        if label in plan[step][0]:
                            advance(progressed, step + 1, (start, (*evidence, row)), plan)
                    if label in plan[0][0]:
                        advance(progressed, 1, (time, (row,)), plan)
                    if len(plan) in progressed:
                        start, evidence = progressed[len(plan)]
                        completion = {"path": name, "positions": list(evidence), "duration": time - start}
                        completions[name] += 1
                        break
                    states[i] = progressed
                if completion is not None:
                    break
            outcomes.append({"group": key, "completion": completion})
        return WorkflowReport({"entities": outcomes, "path_completions": {name: completions[name] for name in paths}},
                              name="flexible_funnel")
