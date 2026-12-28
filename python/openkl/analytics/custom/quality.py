"""Profiling, explicit data contracts, and positional validation reports."""

from collections.abc import Mapping
import math

import numpy as np

from ._utils import (column_view, columns as select_columns, groups, key_rows, require_scalar,
                     scalar_values, real, values_from_view)


def _profile_summary(series, kind):
    from... import _openkl
    if kind in {"Float32", "Float64", "Int32", "Int64", "UInt8", "Bool", "String", "Categorical"}:
        summary = _openkl.workflow_column_summary(series._col)
        if summary["supported"]:
            numeric = bool(summary["numeric"])
            return {"count": int(summary["count"]), "missing_count": int(summary["missing_count"]),
                    "distinct_count": int(summary["distinct_count"]), "numeric": numeric,
                    "nonfinite_count": int(summary["nonfinite_count"]) if numeric else 0,
                    "min": summary["min"] if numeric else None, "max": summary["max"] if numeric else None}
    view = column_view_from_series(series, kind)
    count = len(view.nulls)
    missing = int(view.nulls.sum()) if count else 0
    present = [python for python in _present(view)]
    distinct = len(set(present))
    numeric = view.values.ndim == 1 and view.values.dtype.kind in "iuf"
    finite = [v for v in present if math.isfinite(v)] if numeric else []
    return {"count": count, "missing_count": missing, "distinct_count": distinct, "numeric": numeric,
            "nonfinite_count": sum(not math.isfinite(v) for v in present) if numeric else 0,
            "min": min(finite) if finite else None, "max": max(finite) if finite else None}


def column_view_from_series(series, kind):
    from ._utils import ColumnView
    values = np.asarray(series.to_numpy())
    nulls = np.asarray(series.is_null().to_numpy(), dtype=bool)
    return ColumnView(series, kind, values, nulls)


def _present(view):
    if view.values.dtype.kind in "OM":
        data = view.series.to_list()
    else:
        data = view.values.tolist()
        if view.kind == "Bool":
            data = [bool(value) for value in data]
    return [data[i] for i in range(len(data)) if not view.nulls[i]]


def _bound_failures(view, spec):
    """Return sorted numeric violations, or None to use Python scalar semantics."""
    values = view.values
    failures = []
    for rule in ("min", "max"):
        if rule not in spec:
            continue
        limit = spec[rule]
        if type(limit) not in (int, float):
            return None
        minimum = rule == "min"
        if values.dtype.kind in "iu":
            threshold = math.ceil(limit) if minimum else math.floor(limit)
            dtype = np.iinfo(values.dtype)
            if (minimum and threshold <= dtype.min) or (not minimum and threshold >= dtype.max):
                continue
            if (minimum and threshold > dtype.max) or (not minimum and threshold < dtype.min):
                invalid = ~view.nulls
            else:
                scalar = values.dtype.type(threshold)
                invalid = ((values < scalar) if minimum else (values > scalar)) & ~view.nulls
        else:
            threshold = float(limit)
            if threshold != limit:
                return None  # a large integer bound would lose precision as a float
            data = values.astype(np.float64, copy=False)
            invalid = ~(data >= threshold if minimum else data <= threshold) & ~view.nulls
        failures.extend((int(row), rule) for row in np.flatnonzero(invalid))
    failures.sort(key=lambda pair: (pair[0], pair[1] == "max"))
    return failures


def _validate_contract_definition(contract, allow_extra):
    """Validate rule definitions independently of any dataset."""
    if not isinstance(contract, Mapping):
        raise TypeError("contract must be a mapping")
    if not isinstance(allow_extra, bool):
        raise TypeError("allow_extra must be bool")
    supported = {"required", "dtype", "max_missing_rate", "min", "max", "allowed"}
    for name, spec in contract.items():
        if not isinstance(name, str) or not isinstance(spec, Mapping):
            raise TypeError("Contract entries must map column names to rule mappings")
        if set(spec) - supported:
            raise ValueError(f"Unknown contract rules: {set(spec) - supported}")
        if "required" in spec and not isinstance(spec["required"], bool):
            raise TypeError("required must be bool")
        if "dtype" in spec and not isinstance(spec["dtype"], str):
            raise TypeError("dtype must be its exact string representation")
        if "max_missing_rate" in spec:
            real(spec["max_missing_rate"], "max_missing_rate", low=0, high=1)
        for bound in ("min", "max"):
            if bound in spec:
                real(spec[bound], bound)
        if "min" in spec and "max" in spec and spec["min"] > spec["max"]:
            raise ValueError("min cannot exceed max")
        if "allowed" in spec and not isinstance(spec["allowed"], (list, tuple, set, frozenset)):
            raise TypeError("allowed must be a collection of scalar values")


class QualityFunctions:
    def profile_data(self, columns=None):
        """Return per-column dtype, missing/distinct counts, and finite numeric ranges."""
        report = {}
        for name in select_columns(self._frame, columns, nonempty=False):
            series, kind = require_scalar(self._frame, name)
            summary = _profile_summary(series, kind)
            count = summary["count"]
            missing = summary["missing_count"]
            distinct = summary["distinct_count"]
            info = {"dtype": str(series.dtype), "count": count, "missing_count": missing,
                    "missing_rate": missing / count if count else math.nan,
                    "distinct_count": distinct, "constant": count > missing and distinct == 1}
            if summary["numeric"]:
                info.update(min=summary["min"], max=summary["max"], nonfinite_count=summary["nonfinite_count"])
            report[name] = info
        return report

    def validate_rules(self, rules):
        """Evaluate named masks or callables(frame); false/null positions fail.

        Masks must be one-dimensional booleans (or native OpenKL 0/1 masks)
        of exactly the frame length. Callable exceptions propagate unchanged.
        """
        if not isinstance(rules, Mapping):
            raise TypeError("rules must be a mapping of names to masks or callables")
        failures = []
        for name, rule in rules.items():
            if not isinstance(name, str):
                raise TypeError("Rule names must be strings")
            mask = rule(self._frame) if callable(rule) else rule
            if hasattr(mask, "to_numpy"):
                values = np.asarray(mask.to_numpy())
                nulls = np.asarray(mask.is_null().to_numpy(), dtype=bool)
            else:
                values = np.asarray(mask)
                nulls = np.zeros(len(self._frame), dtype=bool)
            if values.ndim != 1 or len(values) != len(self._frame):
                raise ValueError(f"Rule {name!r} must return one value per row")
            if values.dtype.kind == "O":
                if any(v is not None and (not isinstance(v, (bool, int, np.bool_, np.integer)) or v not in (0, 1)) for v in values):
                    raise TypeError(f"Rule {name!r} must return a boolean or 0/1 mask")
                nulls = nulls | np.asarray([v is None for v in values], dtype=bool)
                values = np.asarray([False if v is None else bool(v) for v in values], dtype=bool)
            if values.dtype.kind not in "biu" or not np.isin(values, [0, 1]).all():
                raise TypeError(f"Rule {name!r} must return a boolean or 0/1 mask")
            failures.extend({"row": int(row), "rule": name, "reason": "null" if nulls[row] else "false"}
                            for row in np.flatnonzero(~values.astype(bool) | nulls))
        return {"passed": not failures, "failures": failures, "rules_checked": len(rules)}

    def infer_contract(self, columns=None, max_categories=20):
        """Draft an observed-data contract; review bounds before using on future data."""
        from ._utils import positive_int
        positive_int(max_categories, "max_categories", zero=True)
        profiles = self.profile_data(columns)
        contract = {}
        for name, info in profiles.items():
            spec = {"dtype": info["dtype"], "max_missing_rate": info["missing_rate"] if info["count"] else 1.0}
            if "min" in info and info["min"] is not None:
                spec.update(min=info["min"], max=info["max"])
            elif "min" not in info and info["distinct_count"] <= max_categories:
                spec["allowed"] = list(dict.fromkeys(v for v in scalar_values(self._frame, name) if v is not None))
            contract[name] = spec
        return contract

    def validate_contract(self, contract, allow_extra=True):
        """Return violations of required columns, exact dtype, null rate, bounds or allowed values.

        Missing columns are required unless ``required=False``. Row violations
        contain positions; column-level violations use row=None. Unknown rules
        are rejected so a misspelled contract cannot silently pass.
        """
        _validate_contract_definition(contract, allow_extra)
        failures = []
        for name, spec in contract.items():
            if name not in self._frame.columns:
                if spec.get("required", True):
                    failures.append({"column": name, "row": None, "rule": "required"})
                continue
            view = column_view(self._frame, name)
            dtype_mismatch = "dtype" in spec and str(self._frame[name].dtype) != spec["dtype"]
            if dtype_mismatch:
                failures.append({"column": name, "row": None, "rule": "dtype"})
            rate = int(np.count_nonzero(view.nulls)) / len(view.nulls) if len(view.nulls) else 0
            if rate > spec.get("max_missing_rate", 1):
                failures.append({"column": name, "row": None, "rule": "max_missing_rate"})
            check_bounds = "min" in spec or "max" in spec
            if check_bounds:
                arr = view.values
                if arr.ndim != 1 or arr.dtype.kind not in "iuf":
                    if not dtype_mismatch:
                        raise TypeError("Numeric bounds require numeric columns")
                    check_bounds = False
            if "allowed" not in spec:
                if not check_bounds:
                    continue
                invalid = _bound_failures(view, spec)
                if invalid is not None:
                    failures.extend({"column": name, "row": row, "rule": bound} for row, bound in invalid)
                    continue
            values = values_from_view(view)
            for row, value in enumerate(values):
                if value is None:
                    continue
                for bound, fails in (("min", lambda x: not x >= spec["min"]),
                                     ("max", lambda x: not x <= spec["max"])):
                    if check_bounds and bound in spec and fails(value):
                        failures.append({"column": name, "row": row, "rule": bound})
                if "allowed" in spec and value not in spec["allowed"]:
                    failures.append({"column": name, "row": row, "rule": "allowed"})
        if not allow_extra:
            failures.extend({"column": name, "row": None, "rule": "extra"}
                            for name in self._frame.columns if name not in contract)
        return {"passed": not failures, "failures": failures}

    def split_contract(self, contract, *, allow_extra=True):
        """Return accepted rows, rejected rows and failures from a saved contract.

        A schema or batch-level violation rejects the entire batch. Failure
        positions always refer to the original input.
        """
        from ._utils import gather
        from .reports import WorkflowReport

        result = self.validate_contract(contract, allow_extra=allow_extra)
        rejected = np.zeros(len(self._frame), dtype=bool)
        batch_failed = False
        for failure in result["failures"]:
            row = failure["row"]
            if row is None:
                batch_failed = True
            else:
                rejected[row] = True
        if batch_failed:
            rejected[:] = True
        positions = np.flatnonzero(rejected)
        return WorkflowReport({**result, "data": gather(self._frame, np.flatnonzero(~rejected)),
                               "rejected": gather(self._frame, positions),
                               "rejected_positions": positions, "batch_failed": batch_failed},
                              name="split_contract")

    def missing_patterns(self, columns=None):
        """Return missing-column patterns, counts and original row positions."""
        names = select_columns(self._frame, columns)
        arrays = [scalar_values(self._frame, name) for name in names]
        patterns = groups([tuple(name for name, values in zip(names, arrays) if values[row] is None)
                           for row in range(len(self._frame))])
        return [{"columns": pattern, "count": len(rows), "rows": rows}
                for pattern, rows in patterns.items()]

    def duplicate_groups(self, keys=None, min_count=2):
        """Return equal-key groups meeting min_count, treating null keys as equal."""
        from ._utils import positive_int
        positive_int(min_count, "min_count")
        return [{"key": key, "count": len(rows), "rows": rows}
                for key, rows in groups(key_rows(self._frame, keys)).items()
                if len(rows) >= min_count]
