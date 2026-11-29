"""Mapping-compatible workflow reports and explicit, versioned JSON encoding."""

from collections.abc import Mapping
from html import escape
import json
import math
from pathlib import Path

import numpy as np


def encode(value):
    """Encode supported report/state values; frames become metadata, never cell data."""
    from...core.dataframe import DataFrame
    from...core.series import Series
    if isinstance(value, DataFrame):
        return {"$frame": {"rows": len(value), "columns": value.columns,
                           "dtypes": {k: str(v) for k, v in value.dtypes.items()}}}
    if isinstance(value, Series):
        return {"$series": {"rows": len(value), "name": value.name, "dtype": str(value.dtype)}}
    if isinstance(value, np.ndarray):
        return encode(value.tolist())
    if isinstance(value, np.generic):
        return encode(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return {"$float": "nan" if math.isnan(value) else "inf" if value > 0 else "-inf"}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, tuple):
        return {"$tuple": [encode(v) for v in value]}
    if isinstance(value, list):
        return [encode(v) for v in value]
    if isinstance(value, Mapping):
        if all(isinstance(k, str) and not k.startswith("$") for k in value):
            return {k: encode(v) for k, v in value.items()}
        return {"$map": [[encode(k), encode(v)] for k, v in value.items()]}
    raise TypeError(f"Unsupported report/state value: {type(value).__name__}")


def decode(value):
    """Restore tuples/nonfinite scalars; frame/series metadata stays descriptive."""
    if isinstance(value, list):
        return [decode(v) for v in value]
    if isinstance(value, dict):
        if set(value) == {"$float"}:
            if value["$float"] not in {"nan", "inf", "-inf"}:
                raise ValueError("Invalid nonfinite scalar tag")
            return float(value["$float"])
        if set(value) == {"$tuple"}:
            return tuple(decode(v) for v in value["$tuple"])
        if set(value) == {"$map"}:
            return {decode(k): decode(v) for k, v in value["$map"]}
        return {k: decode(v) for k, v in value.items()}
    return value


def dumps(payload):
    return json.dumps(encode(payload), ensure_ascii=False, allow_nan=False, indent=2)


def loads(text):
    def reject(value):
        raise ValueError(f"Nonstandard JSON constant {value}")
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    return decode(json.loads(text, parse_constant=reject, object_pairs_hook=unique_pairs))


class WorkflowReport(Mapping):
    """Read-only mapping interface over a result, plus metadata-only exports.

    The mapping may contain a real frame at 'data'. JSON/HTML exports replace
    frames and Series with descriptors; loading a report never reconstructs
    those data buffers. Caller-supplied report values are otherwise preserved.
    """
    def __init__(self, result, *, name="workflow"):
        if not isinstance(result, Mapping):
            raise TypeError("result must be a mapping")
        if not isinstance(name, str):
            raise TypeError("name must be a string")
        self._result = dict(result)
        self.name = name

    def __getitem__(self, key):
        return self._result[key]

    def __iter__(self):
        return iter(self._result)

    def __len__(self):
        return len(self._result)

    def summary(self):
        result = {"name": self.name, "fields": list(self._result)}
        for key in ("passed", "rows", "count", "rules_checked"):
            if key in self._result:
                result[key] = self._result[key]
        for key in ("failures", "changes", "warnings", "excluded", "steps"):
            if key in self._result:
                result[key + "_count"] = len(self._result[key])
        if "data" in self._result:
            result["data"] = encode(self._result["data"])
        return result

    def _selected(self, fields=None):
        if fields is None:
            return self._result
        fields = [fields] if isinstance(fields, str) else list(fields)
        if len(fields) != len(set(fields)) or any(field not in self._result for field in fields):
            raise ValueError("fields must be distinct report keys")
        return {field: self._result[field] for field in fields}

    def to_json(self, path=None, *, fields=None):
        text = dumps({"format": "openkl.workflow_report", "version": 1,
                      "name": self.name, "result": self._selected(fields)})
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_json(cls, text):
        value = loads(text)
        if not isinstance(value, dict) or value.get("format") != "openkl.workflow_report" or value.get("version") != 1:
            raise ValueError("Unsupported workflow report format/version")
        return cls(value["result"], name=value["name"])

    def to_html(self, path=None, *, fields=None):
        title = escape(self.name)
        payload = dumps(self._selected(fields))
        text = ("<!doctype html><html lang=\"en\"><meta charset=\"utf-8\">"
                f"<title>{title}</title><body><h1>{title}</h1>"
                f"<pre>{escape(payload)}</pre></body></html>")
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text


class ReportFunctions:
    def report(self, result, *, name="workflow"):
        """Wrap an existing result in a WorkflowReport without changing legacy APIs."""
        return WorkflowReport(result, name=name)
