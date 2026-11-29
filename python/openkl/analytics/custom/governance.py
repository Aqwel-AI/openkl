"""Audited checks for contracts, text repairs, measurements, and timestamps."""

from collections import Counter, defaultdict
from collections.abc import Mapping
from datetime import datetime, timezone
import math
import unicodedata
from zoneinfo import ZoneInfo

import numpy as np

from ._utils import check_frame, column_view, columns, gather, key_rows, numeric, real, scalar_values, series
from .comparison import _equal
from .reports import WorkflowReport


def _keys(frame, other, by, other_by):
    left = columns(frame, by)
    right = columns(other, left if other_by is None else other_by)
    if [frame[name].dtype for name in left] != [other[name].dtype for name in right]:
        raise TypeError("Corresponding key dtypes must match")
    return left, right


def _group_sums(frame, by, value):
    keys = key_rows(frame, by, allow_null=False, precise_time=True)
    values, _ = numeric(frame, value, finite=True)
    parts = defaultdict(list)
    for key, amount in zip(keys, values.tolist()):
        parts[key].append(amount)
    add = sum if values.dtype.kind in "iu" else math.fsum
    return {key: add(amounts) for key, amounts in parts.items()}


def _stable_median(items):
    ordered = sorted(items)
    middle = len(ordered) // 2
    high = ordered[middle]
    if len(ordered) % 2:
        return high
    low = ordered[middle - 1]
    if low == high:
        return low
    if isinstance(low, int) and isinstance(high, int):
        combined = low + high
        return combined // 2 if combined % 2 == 0 else combined / 2
    return low / 2 + high / 2


# Each entry stores the scale and offset to the base unit.
_UNITS = {
    "kg": ("mass", 1, 0), "g": ("mass", 0.001, 0),
    "lb": ("mass", 0.45359237, 0), "oz": ("mass", 0.028349523125, 0),
    "m": ("length", 1, 0), "cm": ("length", 0.01, 0), "km": ("length", 1000, 0),
    "ft": ("length", 0.3048, 0), "in": ("length", 0.0254, 0),
    "c": ("temperature", 1, 0), "f": ("temperature", 5 / 9, 32),
    "k": ("temperature", 1, 273.15),
}


class GovernanceFunctions:
    def reconcile_hierarchy(self, reference, *, levels, value, right_value=None, rtol=0, atol=0):
        """Compare totals at each prefix of an ordered hierarchy of group keys."""
        frame = self._frame
        reference = check_frame(reference)
        levels, _ = _keys(frame, reference, levels, None)
        rtol = real(rtol, "rtol", low=0)
        atol = real(atol, "atol", low=0)
        right_value = value if right_value is None else right_value
        rows = []
        matches = True
        for depth in range(1, len(levels) + 1):
            path = levels[:depth]
            before = _group_sums(reference, path, right_value)
            after = _group_sums(frame, path, value)
            for key in dict.fromkeys([*before, *after]):
                old, current = before.get(key), after.get(key)
                matched = old is not None and current is not None and _equal(current, old, rtol, atol)
                matches &= matched
                rows.append({"level": depth, "columns": path, "key": key, "reference": old,
                             "actual": current, "matched": matched,
                             "delta": current - old if current is not None and old is not None else None})
        return WorkflowReport({"passed": matches, "groups": rows}, name="hierarchy_reconciliation")

    def validate_relationships(self, tables, rules):
        """Evaluate named foreign-key and grouped-sum rules between tables.

        Each rule supplies kind, table, and by, plus optional right_by.
        Grouped-sum rules supply value and optionally right_value and tolerances.
        Invalid or missing measurements are rejected instead of silently omitted.
        """
        if not isinstance(tables, Mapping) or not isinstance(rules, Mapping):
            raise TypeError("tables and rules must be mappings")
        frame = self._frame
        checks = {}
        for name, options in rules.items():
            if not isinstance(name, str) or not isinstance(options, Mapping):
                raise ValueError("Relationship rules must have names and settings")
            spec = dict(options)
            kind = spec.pop("kind", None)
            related = check_frame(tables[spec.pop("table")])
            by, right_by = _keys(frame, related, spec.pop("by"), spec.pop("right_by", None))
            if kind == "foreign_key":
                result = frame.custom.validate_foreign_keys(related, by, right_by, **spec)
                failures = result["failures"]
            elif kind == "grouped_sum":
                value = spec.pop("value")
                right_value = spec.pop("right_value", value)
                rtol = real(spec.pop("rtol", 0), "rtol", low=0)
                atol = real(spec.pop("atol", 0), "atol", low=0)
                if spec:
                    raise ValueError(f"Unknown grouped-sum options: {sorted(spec)}")
                current = _group_sums(frame, by, value)
                expected = _group_sums(related, right_by, right_value)
                failures = [{"key": key, "actual": current.get(key), "expected": expected.get(key)}
                            for key in dict.fromkeys([*current, *expected])
                            if key not in current or key not in expected
                            or not _equal(current[key], expected[key], rtol, atol)]
            else:
                raise ValueError("Use foreign_key or grouped_sum rules")
            checks[name] = {"passed": not failures, "failures": failures}
        return WorkflowReport({"passed": all(item["passed"] for item in checks.values()),
                               "rules": checks}, name="relationship_contract")

    def apply_validation_budgets(self, contract, budgets, *, allow_extra=True):
        """Warn, quarantine, or fail when a contract rule exceeds its budget.

        Budgets map rule names to action and optional max_rows/max_fraction.
        Exceeding either supplied limit triggers the action. Unconfigured
        violations fail by default. Batch-level failures affect all rows
        and always trigger the configured action, even on empty inputs.
        """
        if not isinstance(budgets, Mapping):
            raise TypeError("budgets must map rule names to policies")
        contract_rules = {"required", "extra", "dtype", "max_missing_rate", "min", "max", "allowed"}
        policies = {}
        for rule, spec in budgets.items():
            if rule not in contract_rules or not isinstance(spec, Mapping):
                raise ValueError(f"Unknown rule budget: {rule!r}")
            if set(spec) - {"action", "max_rows", "max_fraction"} or spec.get("action") not in {
                    "warn", "quarantine", "fail"}:
                raise ValueError(f"Invalid budget for {rule!r}")
            count = spec.get("max_rows")
            if count is not None and (type(count) is not int or count < 0):
                raise ValueError("max_rows must be a nonnegative integer")
            fraction = spec.get("max_fraction")
            if fraction is not None:
                fraction = real(fraction, "max_fraction", low=0, high=1)
            policies[rule] = (spec["action"], 0 if count is None and fraction is None else count, fraction)
        frame = self._frame
        failures = frame.custom.validate_contract(contract, allow_extra=allow_extra)["failures"]
        affected = defaultdict(set)
        for failure in failures:
            affected[failure["rule"]].add(failure["row"])
        quarantined = np.zeros(len(frame), dtype=bool)
        rejected_batch = False
        decisions = []
        for rule, positions in affected.items():
            action, count_limit, fraction_limit = policies.get(rule, ("fail", 0, None))
            whole_batch = None in positions
            count = len(frame) if whole_batch else len(positions)
            fraction = count / len(frame) if len(frame) else 0
            triggered = (whole_batch or count_limit is not None and count > count_limit
                         or fraction_limit is not None and fraction > fraction_limit)
            decisions.append({"rule": rule, "rows": count, "fraction": fraction,
                              "action": action if triggered else "allow"})
            if triggered and action == "fail":
                rejected_batch = True
            elif triggered and action == "quarantine":
                if whole_batch:
                    quarantined[:] = True
                else:
                    quarantined[list(positions)] = True
        if rejected_batch:
            quarantined[:] = True
        return WorkflowReport({"data": gather(frame, np.flatnonzero(~quarantined)),
                               "rejected": gather(frame, np.flatnonzero(quarantined)),
                               "passed": not rejected_batch, "decisions": decisions,
                               "failures": failures}, name="validation_budget")

    def segment_anomalies(self, value, *, by, reference=None, threshold=3.5, min_count=3):
        """Flag deviations from each segment's median using scaled MAD.

        A constant baseline flags any different finite observation. Small
        segments are reported without flags. The optional reference fits the
        thresholds on a separate frame.
        """
        from ._utils import positive_int

        frame = self._frame
        baseline = frame if reference is None else check_frame(reference)
        by, _ = _keys(frame, baseline, by, None)
        threshold = real(threshold, "threshold", low=0)
        min_count = positive_int(min_count, "min_count")
        grouped = defaultdict(list)
        base_values, valid_base = numeric(baseline, value)
        for key, amount, valid in zip(key_rows(baseline, by, allow_null=False, precise_time=True),
                                      base_values.tolist(), valid_base):
            if valid:
                grouped[key].append(amount)
        centers, summaries = {}, []
        for key, amounts in grouped.items():
            if len(amounts) < min_count:
                summaries.append({"group": key, "count": len(amounts), "center": None, "mad": None})
                continue
            center = _stable_median(amounts)
            mad = _stable_median(abs(amount - center) for amount in amounts)
            centers[key] = (center, mad)
            summaries.append({"group": key, "count": len(amounts), "center": center, "mad": mad})
        observed, valid_rows = numeric(frame, value)
        flags, insufficient = [], []
        for row, (key, amount, valid) in enumerate(zip(
                key_rows(frame, by, allow_null=False, precise_time=True), observed.tolist(), valid_rows)):
            if not valid:
                continue
            if key not in centers:
                insufficient.append(row)
                continue
            center, mad = centers[key]
            score = (abs(amount - center) / mad) / 1.4826 if mad else None
            if (mad == 0 and amount != center) or (score is not None and score > threshold):
                flags.append({"row": row, "group": key, "value": amount, "score": score,
                              "reason": "zero_spread" if mad == 0 else "threshold"})
        return WorkflowReport({"anomalies": flags, "segments": summaries,
                               "insufficient_reference_rows": insufficient}, name="segment_anomalies")

    def normalize_units(self, value, unit, *, target, output=None):
        """Add converted values while preserving the raw value and unit columns."""
        frame = self._frame
        output = f"{value}_normalized" if output is None else output
        if not isinstance(output, str) or not output or output in frame.columns:
            raise ValueError("Choose a new output column name")
        if not isinstance(target, str) or target.strip().casefold() not in _UNITS:
            raise ValueError("Unknown target unit")
        target = target.strip().casefold()
        dimension, dest_scale, dest_offset = _UNITS[target]
        numbers, valid = numeric(frame, value)
        units = scalar_values(frame, unit)
        converted, failures = [], []
        for row, (number, label, usable) in enumerate(zip(numbers.tolist(), units, valid)):
            result = None
            source = _UNITS.get(label.strip().casefold()) if isinstance(label, str) else None
            if usable and source is not None and source[0] == dimension:
                _, scale, offset = source
                result = ((number - offset) * scale) / dest_scale + dest_offset
                if not math.isfinite(result):
                    result = None
                    failures.append({"row": row, "unit": label, "reason": "overflow"})
            elif usable:
                failures.append({"row": row, "unit": label, "reason": "unknown_or_incompatible_unit"})
            converted.append(result)
        data = gather(frame, np.arange(len(frame)))
        data[output] = series(converted, output)
        return WorkflowReport({"data": data, "failures": failures, "target_unit": target,
                               "output_column": output}, name="unit_normalization")

    def audit_local_times(self, column, *, zone, date_format=None):
        """Classify naive local timestamps as unique, ambiguous, nonexistent, or invalid."""
        tz = ZoneInfo(zone)
        view = column_view(self._frame, column)
        raw = (view.values.astype("datetime64[us]").tolist() if view.values.dtype.kind == "M"
               else scalar_values(self._frame, column))
        results, counts = [], Counter()
        for row, (value, null) in enumerate(zip(raw, view.nulls)):
            candidates = []
            if value is None or null:
                status = "missing"
            else:
                try:
                    if isinstance(value, str):
                        local = datetime.strptime(value, date_format) if date_format else datetime.fromisoformat(value)
                    else:
                        local = value
                    if not isinstance(local, datetime) or local.tzinfo is not None:
                        raise ValueError("Expected a naive local timestamp")
                    for fold in (0, 1):
                        utc = local.replace(tzinfo=tz, fold=fold).astimezone(timezone.utc)
                        if utc.astimezone(tz).replace(tzinfo=None) == local and utc not in candidates:
                            candidates.append(utc)
                    status = ("nonexistent", "unique", "ambiguous")[len(candidates)]
                except (ValueError, OverflowError):
                    status = "invalid"
            counts[status] += 1
            results.append({"row": row, "status": status,
                            "utc_candidates": [instant.isoformat() for instant in sorted(candidates)]})
        return WorkflowReport({"zone": zone, "rows": results, "counts": dict(counts)}, name="local_time_audit")

    def suggest_category_repairs(self, column, allowed, *, aliases=None):
        """Suggest edits only for explicit aliases or unique normalized label matches."""
        if isinstance(allowed, str):
            raise TypeError("allowed must contain category strings")
        allowed = set(allowed)
        if not allowed or any(not isinstance(value, str) for value in allowed):
            raise ValueError("Choose allowed text categories")
        aliases = {} if aliases is None else dict(aliases)
        if any(not isinstance(key, str) or value not in allowed for key, value in aliases.items()):
            raise ValueError("Aliases must map text to allowed categories")

        def normalize(value):
            return unicodedata.normalize("NFKC", value).strip().casefold()

        normalized = defaultdict(list)
        for value in sorted(allowed):
            normalized[normalize(value)].append(value)
        suggestions, unresolved = [], []
        for row, value in enumerate(scalar_values(self._frame, column)):
            if value is None or value in allowed:
                continue
            if not isinstance(value, str):
                raise TypeError("Repairs require a text column")
            if value in aliases:
                candidates, method = [aliases[value]], "explicit_alias"
            else:
                candidates, method = normalized[normalize(value)], "normalized_exact"
            if len(candidates) == 1:
                suggestions.append({"row": row, "before": value, "suggested": candidates[0],
                                    "confidence": "high", "method": method})
            else:
                unresolved.append({"row": row, "value": value, "candidates": candidates})
        return WorkflowReport({"suggestions": suggestions, "unresolved": unresolved}, name="category_repairs")
