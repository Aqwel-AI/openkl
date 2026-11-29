"""Gap-aware gridding and rolling aggregates over elapsed time."""

from bisect import bisect_left
from numbers import Integral

from ._utils import numeric, positive_int, real
from .events import _event_groups, _times
from .reports import WorkflowReport


_FLOAT_UNIT_BITS = 1074
_FLOAT_SCALE = 1 << _FLOAT_UNIT_BITS


def _float_units(value):
    """Represent a finite float in units of the smallest positive float64."""
    numerator, denominator = value.as_integer_ratio()
    return numerator << (_FLOAT_UNIT_BITS - denominator.bit_length() + 1)


class TimeWindowFunctions:
    def fill_time_gaps(self, on, value, *, step, by=None, method="none", max_rows=1_000_000):
        """Insert points on each group's integer grid and label their provenance.

        The grid spans the earliest to latest observation. Existing nulls
        remain missing. Forward fill uses the last valid observation and
        linear fill requires a valid observation on either side.
        """
        if method not in {"none", "ffill", "linear"}:
            raise ValueError("method must be none, ffill, or linear")
        step = positive_int(step, "step")
        max_rows = positive_int(max_rows, "max_rows", zero=True)
        times = _times(self._frame, on)
        if any(not isinstance(time, Integral) for time in times):
            raise TypeError("Gap filling requires integer time units")
        values, valid = numeric(self._frame, value)
        values = values.tolist()
        groups = _event_groups(self._frame, by)
        plans = []
        size = 0
        for key, rows in groups.items():
            if not rows:
                continue
            index = {times[row]: row for row in rows}
            if len(index) != len(rows):
                raise ValueError(f"Duplicate time points in group {key!r}")
            start, end = min(index), max(index)
            if any((time - start) % step for time in index):
                raise ValueError(f"Observations are off the time grid in group {key!r}")
            size += (end - start) // step + 1
            if size > max_rows:
                raise ValueError("Gap filling exceeds max_rows")
            plans.append((key, index, start, end))
        points = []
        for key, index, start, end in plans:
            available = sorted(time for time, row in index.items() if valid[row])
            for time in range(start, end + 1, step):
                row = index.get(time)
                evidence = []
                if row is not None:
                    number, source = (values[row], "observed") if valid[row] else (None, "missing")
                    evidence = [row]
                else:
                    number, source = None, "missing"
                    right = bisect_left(available, time)
                    if right and method == "ffill":
                        row_before = index[available[right - 1]]
                        number, source, evidence = values[row_before], "carried_forward", [row_before]
                    elif right and right < len(available) and method == "linear":
                        a, b = available[right - 1], available[right]
                        row_before, row_after = index[a], index[b]
                        fraction = (time - a) / (b - a)
                        number = (1 - fraction) * values[row_before] + fraction * values[row_after]
                        source, evidence = "interpolated", [row_before, row_after]
                points.append({"group": key, "time": time, "value": number, "source": source,
                               "source_rows": evidence})
        return WorkflowReport({"points": points, "rows": size, "step": step}, name="filled_time_grid")

    def rolling_time_summary(self, on, value, *, window, by=None, include_current=True, min_periods=1):
        """Compute trailing counts, sums and means aligned to the input rows.

        The lower bound is exclusive. Set include_current=False to exclude
        all events at the current timestamp. Otherwise, ties share a window.
        Nonfinite values do not contribute to the aggregate.
        """
        window = real(window, "window", low=0)
        if not window:
            raise ValueError("window must be positive")
        if type(include_current) is not bool:
            raise TypeError("include_current must be bool")
        min_periods = positive_int(min_periods, "min_periods")
        times = _times(self._frame, on)
        data, valid = numeric(self._frame, value)
        values = data.tolist()
        floating = data.dtype.kind == "f"
        rows = [None] * len(times)
        for key, positions in _event_groups(self._frame, by).items():
            order = sorted(positions, key=times.__getitem__)
            denominator = _FLOAT_SCALE if floating else 1
            lower = upper = count = 0
            total = 0

            def update(row, direction):
                nonlocal count, total
                if not valid[row]:
                    return
                count += direction
                value = _float_units(values[row]) if floating else values[row]
                total += direction * value

            for row in order:
                time = times[row]
                while upper < len(order) and (times[order[upper]] < time
                                              or include_current and times[order[upper]] == time):
                    update(order[upper], 1)
                    upper += 1
                while lower < upper and time - times[order[lower]] >= window:
                    update(order[lower], -1)
                    lower += 1
                if count >= min_periods:
                    summed = total / denominator if floating else total
                    mean = total / (count * denominator)
                else:
                    summed = mean = None
                rows[row] = {"row": row, "group": key, "count": count, "sum": summed, "mean": mean}
        return WorkflowReport({"windows": rows, "window": window}, name="rolling_time_summary")
