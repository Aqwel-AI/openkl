"""Explicit CSV types, locale parsing, and recoverable record errors."""

from collections.abc import Mapping
import csv
from datetime import datetime
from math import isfinite
from pathlib import Path
import re

from ..analytics.custom.reports import WorkflowReport
from ._arrow_scalar import frame_from_scalar_table


class _RecordLines:
    """Capture the physical lines consumed for the current logical record."""

    def __init__(self, stream):
        self.stream = stream
        self.lines = []

    def __iter__(self):
        return self

    def __next__(self):
        line = next(self.stream)
        self.lines.append(line)
        return line


def _converters(decimal, thousands, date_format):
    for separator in (decimal, thousands):
        if separator is not None and (not isinstance(separator, str) or len(separator) != 1
                                      or separator.isalnum() or separator in "+-eE\r\n"):
            raise ValueError("Number separators must be single non-letter, non-digit characters")
    if decimal is None or thousands == decimal or decimal.isspace():
        raise ValueError("Choose distinct numeric separators and a non-space decimal mark")
    if date_format is not None and not isinstance(date_format, str):
        raise TypeError("date_format must be a strptime format string")
    integer = r"[0-9]+"
    if thousands:
        grouping = re.escape(thousands)
        integer = rf"(?:[0-9]+|[0-9]{{1,3}}(?:{grouping}[0-9]{{3}})+)"
    dec = re.escape(decimal)
    int_pattern = re.compile(rf"[+-]?{integer}\Z")
    float_pattern = re.compile(rf"[+-]?(?:{integer}(?:{dec}[0-9]*)?|{dec}[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")

    def parse_int(text):
        value = text.strip()
        if not int_pattern.fullmatch(value):
            raise ValueError("expected an integer")
        value = int(value.replace(thousands, "") if thousands else value)
        if not -(1 << 63) <= value < 1 << 63:
            raise ValueError("integer outside int64 range")
        return value

    def parse_float(text):
        value = text.strip()
        if not float_pattern.fullmatch(value):
            raise ValueError("expected a finite number")
        if thousands:
            value = value.replace(thousands, "")
        value = float(value.replace(decimal, "."))
        if not isfinite(value):
            raise ValueError("number outside finite float64 range")
        return value

    def parse_bool(text):
        word = text.strip().lower()
        if word in {"true", "1"}:
            return True
        if word in {"false", "0"}:
            return False
        raise ValueError("expected true, false, 1, or 0")

    def parse_timestamp(text):
        value = text.strip()
        date = datetime.strptime(value, date_format) if date_format else datetime.fromisoformat(value)
        if date.tzinfo is not None:
            raise ValueError("expected a timestamp without a timezone")
        # Check before Arrow's ns conversion, which cannot represent all
        # Python datetimes. Python datetimes have microsecond resolution.
        if not datetime(1677, 9, 21, 0, 12, 43, 145225) <= date <= datetime(2262, 4, 11, 23, 47, 16, 854775):
            raise ValueError("timestamp outside nanosecond range")
        return date

    return {"string": str, "int64": parse_int, "float64": parse_float,
            "bool": parse_bool, "timestamp": parse_timestamp}


def read_csv_schema(path, schema, *, delimiter=",", invalid="raise", malformed="raise",
                    missing_columns="raise", extra_columns="raise", null_values=("",),
                    decimal=".", thousands=None, date_format=None, encoding="utf-8-sig"):
    """Read a CSV into declared scalar types and report rejected records.

    Supported types are string, int64, float64, bool, and timestamp. Invalid
    typed fields can raise, become nulls, or quarantine the entire record.
    CSV syntax errors and wrong field counts can raise or be quarantined.
    Positions are one-based logical record and physical line numbers; the
    header is record 1. An unterminated quoted field can consume to EOF.
    """
    import pyarrow as pa

    if not isinstance(schema, Mapping) or not schema or any(
            not isinstance(name, str) or not name for name in schema):
        raise ValueError("schema must map named columns to supported scalar types")
    if invalid not in {"raise", "coerce", "quarantine"} or malformed not in {"raise", "quarantine"}:
        raise ValueError("Unknown invalid or malformed record policy")
    if missing_columns not in {"raise", "null"} or extra_columns not in {"raise", "ignore"}:
        raise ValueError("Unknown CSV column policy")
    if isinstance(null_values, str):
        raise TypeError("null_values must be a collection of strings")
    null_tokens = set(null_values)
    if not all(isinstance(value, str) for value in null_tokens):
        raise TypeError("null_values must contain strings")
    parse = _converters(decimal, thousands, date_format)
    dtypes = {"string": pa.string(), "int64": pa.int64(), "float64": pa.float64(),
              "bool": pa.bool_(), "timestamp": pa.timestamp("ns")}
    if any(not isinstance(dtype, str) or dtype not in parse for dtype in schema.values()):
        raise ValueError("CSV types must be string, int64, float64, bool, or timestamp")

    path = Path(path)
    accepted = {column: [] for column in schema}
    rejected, coerced = [], []
    with path.open("r", encoding=encoding, newline="") as stream:
        lines = _RecordLines(stream)
        reader = csv.reader(lines, delimiter=delimiter, strict=True)
        try:
            header = next(reader)
        except (StopIteration, csv.Error) as exc:
            raise ValueError(f"{path}: missing or malformed header") from exc
        if not header or "" in header or len(set(header)) != len(header):
            raise ValueError(f"{path}: header must contain distinct nonempty column names")
        absent = [name for name in schema if name not in header]
        undeclared = [name for name in header if name not in schema]
        if absent and missing_columns == "raise":
            raise ValueError(f"{path}: missing columns {absent}")
        if undeclared and extra_columns == "raise":
            raise ValueError(f"{path}: unexpected columns {undeclared}")
        indices = {name: header.index(name) if name in header else None for name in schema}

        record = 1
        while True:
            lines.lines.clear()
            start = reader.line_num + 1
            record += 1
            error = None
            try:
                row = next(reader)
                if len(row) != len(header):
                    error = f"expected {len(header)} fields, got {len(row)}"
            except StopIteration:
                break
            except csv.Error as exc:
                error = str(exc)
            location = {"source": str(path), "record": record,
                        "start_line": start, "end_line": reader.line_num}
            if error is not None:
                if malformed == "raise":
                    raise ValueError(f"{path}:{start}: {error}")
                rejected.append({**location, "kind": "malformed", "reason": error,
                                 "raw": "".join(lines.lines)})
                continue

            values, failures = {}, []
            for name, dtype in schema.items():
                position = indices[name]
                raw = row[position] if position is not None else None
                if raw is None or raw in null_tokens:
                    values[name] = None
                    continue
                try:
                    values[name] = parse[dtype](raw)
                except ValueError as exc:
                    failures.append({"column": name, "reason": str(exc)})
                    values[name] = None
            if failures:
                if invalid == "raise":
                    first = failures[0]
                    raise ValueError(f"{path}:{start}: {first['column']}: {first['reason']}")
                if invalid == "quarantine":
                    rejected.append({**location, "kind": "invalid_type", "failures": failures,
                                     "raw": "".join(lines.lines)})
                    continue
                coerced.extend({**location, **failure} for failure in failures)
            for name, value in values.items():
                accepted[name].append(value)

    table = pa.table({name: pa.array(accepted[name], type=dtypes[dtype]) for name, dtype in schema.items()})
    return WorkflowReport({"data": frame_from_scalar_table(table), "rows": table.num_rows,
                           "rejected": rejected, "coerced": coerced,
                           "missing_columns": absent, "ignored_columns": undeclared},
                          name="typed_csv")
