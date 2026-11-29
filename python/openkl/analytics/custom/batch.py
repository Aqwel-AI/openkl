"""Exact bounded-report diagnostics over DiskDataset's existing query batches."""

from collections import Counter
from collections.abc import Mapping
import math

import numpy as np

from ._utils import positive_int
from .reports import WorkflowReport


class DiskDiagnostics:
    """Scan one read-only query using an explicit ordered result schema.

    schema maps result columns, in query order, to int64/float64/string. Memory
    grows with the existing query batch, schema and capped failure examples;
    distinct values are deliberately not collected. SQLite's internal query
    memory is not a hard-bounded resource controlled by this wrapper.
    """
    def __init__(self, dataset):
        self._dataset = dataset

    def _scan(self, sql, schema, parameters, batch_size, contract, allow_extra, max_failures):
        from...core.dataframe import DataFrame
        if not isinstance(schema, dict) or not schema or any(not isinstance(k, str) for k in schema):
            raise ValueError("schema must be a nonempty ordered column mapping")
        if any(v not in {"int64", "float64", "string"} for v in schema.values()):
            raise ValueError("Disk result schema types must be int64, float64 or string")
        positive_int(batch_size, "batch_size")
        positive_int(max_failures, "max_failures", zero=True)
        names = list(schema)
        template = DataFrame({name: np.array([], dtype={"int64": "int64", "float64": "float64", "string": "str"}[kind])
                              for name, kind in schema.items()}, device="cpu")
        if contract is not None and not isinstance(contract, Mapping):
            raise TypeError("contract must be a mapping")
        checked = template.custom.validate_contract(contract or {}, allow_extra=allow_extra)
        failures, failure_counts, failure_count = [], Counter(), 0
        def fail(column, row, rule):
            nonlocal failure_count
            failure_count += 1
            failure_counts[rule] += 1
            if len(failures) < max_failures:
                failures.append({"column": column, "row": row, "rule": rule})
        for item in checked["failures"]:
            fail(item["column"], None, item["rule"])
        stats = {name: {"dtype": kind, "missing_count": 0, "type_mismatch_count": 0,
                        "finite_count": 0, "nonfinite_count": 0, "min": None, "max": None, "sum": 0}
                 for name, kind in schema.items()}
        row_count = 0
        with self._dataset.query_batches(sql, parameters, batch_size=int(batch_size)) as batches:
            for batch in batches:
                float_parts = {name: [] for name, kind in schema.items() if kind == "float64"}
                for values in batch:
                    if len(values) != len(names):
                        raise ValueError("Query result width does not match schema")
                    for name, value in zip(names, values):
                        item, kind = stats[name], schema[name]
                        if value is None:
                            item["missing_count"] += 1
                            continue
                        valid_type = (isinstance(value, str) if kind == "string" else
                                      isinstance(value, int) and not isinstance(value, bool) if kind == "int64" else
                                      isinstance(value, (int, float)) and not isinstance(value, bool))
                        if not valid_type:
                            item["type_mismatch_count"] += 1
                            fail(name, row_count, "type_mismatch")
                            continue
                        if kind != "string":
                            if math.isfinite(value):
                                item["finite_count"] += 1
                                item["min"] = value if item["min"] is None else min(item["min"], value)
                                item["max"] = value if item["max"] is None else max(item["max"], value)
                                if kind == "int64":
                                    item["sum"] += value
                                else:
                                    float_parts[name].append(value)
                            else:
                                item["nonfinite_count"] += 1
                        spec = (contract or {}).get(name, {})
                        if "min" in spec and not value >= spec["min"]:
                            fail(name, row_count, "min")
                        if "max" in spec and not value <= spec["max"]:
                            fail(name, row_count, "max")
                        if "allowed" in spec and value not in spec["allowed"]:
                            fail(name, row_count, "allowed")
                    row_count += 1
                for name, values in float_parts.items():
                    stats[name]["sum"] = math.fsum([stats[name]["sum"], math.fsum(values)])
        for name, item in stats.items():
            item["count"] = row_count
            item["missing_rate"] = item["missing_count"] / row_count if row_count else None
            if item["dtype"] == "string":
                for field in ("finite_count", "nonfinite_count", "min", "max", "sum"):
                    item.pop(field)
            else:
                item["mean"] = item["sum"] / item["finite_count"] if item["finite_count"] else None
            maximum = (contract or {}).get(name, {}).get("max_missing_rate", 1)
            if row_count and item["missing_rate"] > maximum:
                fail(name, None, "max_missing_rate")
        return WorkflowReport({"rows": row_count, "columns": stats, "passed": failure_count == 0,
                               "failure_count": failure_count, "failure_counts": dict(failure_counts),
                               "failures": failures, "failures_truncated": failure_count > len(failures),
                               "parameters": {"batch_size": int(batch_size), "max_failures": int(max_failures)}}, name="disk_diagnostics")

    def profile(self, sql, schema, parameters=(), *, batch_size=4096):
        """Return exact row/null/finite counts, numeric ranges/sums/means; no distinct counts."""
        return self._scan(sql, schema, parameters, batch_size, None, True, 100)

    def validate_contract(self, sql, schema, contract, parameters=(), *, batch_size=4096,
                          allow_extra=True, max_failures=100):
        """Check the existing contract rules, with exact failure totals and capped examples.

        Result schema is explicit: dynamic SQLite values are checked against it.
        Column-level dtype rules compare declared int64/float64/string types.
        Missing-rate rules are evaluated across the complete query, not per batch.
        """
        return self._scan(sql, schema, parameters, batch_size, contract, allow_extra, max_failures)
