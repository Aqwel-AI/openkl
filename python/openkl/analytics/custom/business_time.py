"""Workday, fiscal-period and comparable-period calendar operations."""

from collections import defaultdict
from datetime import date, datetime, timedelta
import math

from ._utils import check_frame, column_view, numeric, positive_int, scalar_values
from .reports import WorkflowReport


def _day(value):
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        return date.fromisoformat(value)
    raise TypeError("Calendar dates must be ISO date strings or datetime values")


def _days(frame, column):
    view = column_view(frame, column)
    values = (view.values.astype("datetime64[D]").tolist() if view.values.dtype.kind == "M"
              else scalar_values(frame, column))
    if any(view.nulls) or any(value is None for value in values):
        raise ValueError("Calendar dates cannot be null")
    return [_day(value) for value in values]


def _sum(values):
    return sum(values) if all(isinstance(x, int) for x in values) else math.fsum(values)


class BusinessCalendar:
    """A workweek, holiday set, week-start day, and fiscal-year start month.

    Weekdays are integers with Monday=0 and Sunday=6. Fiscal labels use the
    calendar year in which the fiscal year begins.
    """

    def __init__(self, *, weekdays=(0, 1, 2, 3, 4), holidays=(), week_start=0, fiscal_start_month=1):
        weekdays = tuple(weekdays)
        if not weekdays or any(type(day) is not int or not 0 <= day <= 6 for day in weekdays):
            raise ValueError("weekdays must contain weekday numbers from 0 to 6")
        if type(week_start) is not int or not 0 <= week_start <= 6:
            raise ValueError("week_start must be from 0 to 6")
        if type(fiscal_start_month) is not int or not 1 <= fiscal_start_month <= 12:
            raise ValueError("fiscal_start_month must be from 1 to 12")
        self._weekdays = frozenset(weekdays)
        self._holidays = frozenset(map(_day, holidays))
        self._week_start = week_start
        self._fiscal_start_month = fiscal_start_month

    def _business_day(self, day):
        return day.weekday() in self._weekdays and day not in self._holidays

    def _span(self, bounds, max_days):
        start, end = map(_day, bounds)
        length = (end - start).days + 1
        if length <= 0:
            raise ValueError("Period end precedes its start")
        if length > max_days:
            raise ValueError("Calendar span exceeds max_days")
        dates = (start + timedelta(days=offset) for offset in range(length))
        return [day for day in dates if self._business_day(day)]

    def _label(self, day, period):
        if period == "business_day":
            return day.isoformat()
        if period == "business_week":
            offset = (day.weekday() - self._week_start) % 7
            return (day - timedelta(days=offset)).isoformat()
        fiscal_month = (day.month - self._fiscal_start_month) % 12 + 1
        year = day.year - int(day.month < self._fiscal_start_month)
        if period == "fiscal_year":
            return f"FY{year}"
        if period == "fiscal_quarter":
            return f"FY{year}-Q{(fiscal_month - 1) // 3 + 1}"
        return f"FY{year}-M{fiscal_month:02d}"

    def rollup(self, frame, *, on, value, period="business_day"):
        """Sum and count finite values by business or fiscal period."""
        frame = check_frame(frame)
        if period not in {"business_day", "business_week", "fiscal_month", "fiscal_quarter", "fiscal_year"}:
            raise ValueError("Unknown calendar period")
        values, valid = numeric(frame, value)
        grouped, excluded = defaultdict(list), []
        for row, (day, number, usable) in enumerate(zip(_days(frame, on), values.tolist(), valid)):
            if not self._business_day(day):
                excluded.append(row)
                continue
            entries = grouped[self._label(day, period)]
            if usable:
                entries.append(number)
        return WorkflowReport({"periods": [{"period": key, "sum": _sum(n), "count": len(n)}
                                           for key, n in sorted(grouped.items())],
                               "nonworking_rows": excluded}, name="calendar_rollup")

    def compare_periods(self, frame, reference, *, on, value, current, baseline, max_days=100_000):
        """Compare equally observed business-day prefixes of two inclusive periods."""
        frame, reference = check_frame(frame), check_frame(reference)
        max_days = positive_int(max_days, "max_days")
        current_days = self._span(current, max_days)
        baseline_days = self._span(baseline, max_days)
        length = min(len(current_days), len(baseline_days))

        def aggregate(table, dates):
            by_date = {day: [] for day in dates}
            values, valid = numeric(table, value)
            for date_value, number, usable in zip(_days(table, on), values.tolist(), valid):
                if usable and date_value in by_date:
                    by_date[date_value].append(number)
            return [_sum(items) for items in by_date.values()]

        now = aggregate(frame, current_days[:length])
        before = aggregate(reference, baseline_days[:length])
        pairs = [{"day_number": i + 1, "current_date": current_days[i].isoformat(),
                  "baseline_date": baseline_days[i].isoformat(), "current": now[i],
                  "baseline": before[i], "delta": now[i] - before[i]} for i in range(length)]
        actual, expected = _sum(now), _sum(before)
        return WorkflowReport({"pairs": pairs, "compared_days": length, "current_business_days": len(current_days),
                               "baseline_business_days": len(baseline_days), "current_total": actual,
                               "baseline_total": expected, "delta": actual - expected},
                              name="comparable_periods")
