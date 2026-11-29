"""Non-mutating cleaning operations with explicit policies and change reports."""

from collections import Counter
import math
import re
import unicodedata
from collections.abc import Mapping

import numpy as np

from ...core.series import Series
from ._utils import (check_frame, columns as select_columns, gather, groups, key_rows,
                     numeric, positive_int, real, require_scalar, scalar_values, series, transformed)


def _text(frame, name):
    values = scalar_values(frame, name)
    if str(frame[name]._col.type()).split(".")[-1] not in {"String", "Categorical"}:
        raise TypeError(f"Column {name!r} must be text")
    return values


def _openkl_mod():
    from ... import _openkl
    return _openkl


def _python_number(value, pattern, decimal, thousands):
    if value is None:
        return None, False
    text = value.strip()
    if pattern.fullmatch(text):
        normalized = text.replace(thousands, "") if thousands else text
        parsed = float(normalized.replace(decimal, "."))
        if math.isfinite(parsed):
            return parsed, False
    return None, True


class CleaningFunctions:
    def normalize_missing_tokens(self, tokens, *, strip=False, casefold=False, _owned=False):
        """Replace configured text sentinels with true nulls in selected columns.

        Pass a mapping of column name to a collection of literal strings.
        Optional whitespace and case normalization affect matching only.
        """
        if not isinstance(tokens, Mapping) or not tokens:
            raise ValueError("Pass a nonempty mapping of columns to missing tokens")
        if not isinstance(strip, bool) or not isinstance(casefold, bool):
            raise TypeError("strip and casefold must be bool")

        def normalize(value):
            if strip:
                value = value.strip()
            return value.casefold() if casefold else value

        replacements, parameters = {}, {}
        for name, options in tokens.items():
            if not isinstance(options, (list, tuple, set, frozenset)) or any(
                    not isinstance(token, str) for token in options):
                raise TypeError("Each column requires a collection of string tokens")
            parameters[name] = sorted(set(options))
            excluded = {normalize(token) for token in options}
            original = _text(self._frame, name)
            output = [None if text is None or normalize(text) in excluded else text for text in original]
            replacements[name] = series(output, name, kind="text")
        return transformed(self._frame, replacements, {"tokens": parameters, "strip": strip,
                           "casefold": casefold}, owned=_owned)

    def normalize_text(self, columns, *, form="NFKC", strip=True, collapse_whitespace=True, case=None, _owned=False):
        """Normalize selected text columns; return data, changes and parameters.

        Unicode form: NFC/NFD/NFKC/NFKD or None; case: lower/upper/casefold
        or None. Missing values remain true nulls. Categorical output is text.
        """
        if form not in {None, "NFC", "NFD", "NFKC", "NFKD"}:
            raise ValueError("Unknown Unicode normalization form")
        if case not in {None, "lower", "upper", "casefold"}:
            raise ValueError("case must be lower, upper, casefold or None")
        if not isinstance(strip, bool) or not isinstance(collapse_whitespace, bool):
            raise TypeError("Whitespace options must be bool")
        replacements = {}
        for name in select_columns(self._frame, columns):
            output = []
            for value in _text(self._frame, name):
                if value is not None:
                    if form:
                        value = unicodedata.normalize(form, value)
                    if collapse_whitespace:
                        value = re.sub(r"\s+", " ", value)
                    if strip:
                        value = value.strip()
                    if case:
                        value = getattr(value, case)()
                output.append(value)
            replacements[name] = series(output, name, kind="text")
        return transformed(self._frame, replacements, {"form": form, "strip": strip,
                           "collapse_whitespace": collapse_whitespace, "case": case}, owned=_owned)

    def parse_numeric(self, columns, *, decimal=".", thousands=None, errors="coerce", _owned=False):
        """Strictly parse text as float64; report invalid strings by row.

        Thousands groups must have exactly three digits. Outer whitespace and
        scientific notation are accepted; currency symbols, NaN and infinity
        are rejected. errors='raise' aborts at the first invalid value;
        errors='coerce' writes a null and returns a failures list.
        """
        for separator in (decimal, thousands):
            if separator is not None and (not isinstance(separator, str) or len(separator) != 1
                                           or separator.isalnum() or separator in "+-eE"):
                raise ValueError("Separators must be single non-alphanumeric characters")
        if decimal is None or decimal == thousands:
            raise ValueError("decimal must be specified and differ from thousands")
        if errors not in {"coerce", "raise"}:
            raise ValueError("errors must be coerce or raise")
        dec = re.escape(decimal)
        integer = r"[0-9]+"
        if thousands:
            integer = rf"(?:[0-9]+|[0-9]{{1,3}}(?:{re.escape(thousands)}[0-9]{{3}})+)"
        pattern = re.compile(rf"[+-]?(?:{integer}(?:{dec}[0-9]*)?|{dec}[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
        native_ok = all(isinstance(char, str) and len(char) == 1 and ord(char) < 128 for char in (decimal, thousands or "."))
        replacements, failures, changes = {}, [], {}
        for name in select_columns(self._frame, columns):
            series_col, kind = require_scalar(self._frame, name)
            if kind not in {"String", "Categorical"}:
                raise TypeError(f"Column {name!r} must be text")
            originals = series_col.to_list()
            nulls = np.asarray(series_col.is_null().to_numpy(), dtype=bool)
            if native_ok:
                from... import _openkl
                values, native_nulls, invalid_rows, deferred, _first_row, _first_text = _openkl.parse_numeric_text(
                    series_col._col, decimal, thousands or "")
                values = np.asarray(values, dtype=np.float64).copy()
                parsed_null = np.asarray(native_nulls, dtype=bool)
                invalid = set(int(row) for row in invalid_rows)
                for row in deferred:
                    row = int(row)
                    parsed, failed = _python_number(originals[row], pattern, decimal, thousands)
                    if failed:
                        invalid.add(row)
                        parsed_null[row] = True
                    else:
                        values[row] = parsed
                        parsed_null[row] = False
            else:
                values = np.zeros(len(originals), dtype=np.float64)
                parsed_null = nulls.copy()
                invalid = set()
                for row, value in enumerate(originals):
                    if nulls[row]:
                        continue
                    parsed, failed = _python_number(value, pattern, decimal, thousands)
                    if failed:
                        invalid.add(row)
                        parsed_null[row] = True
                    else:
                        values[row] = parsed
                        parsed_null[row] = False
            if errors == "raise" and invalid:
                row = min(invalid)
                raise ValueError(f"Invalid numeric text at {name!r}, row {row}: {originals[row]!r}")
            failures.extend({"row": row, "column": name, "value": originals[row], "reason": "invalid_numeric"}
                            for row in sorted(invalid))
            # Same column series() builds from a list with None for nulls.
            data = values.copy()
            data[parsed_null] = np.nan
            replacement = Series(data, name=name, device="cpu")
            if parsed_null.any():
                replacement = Series(_openkl_mod().set_null_mask(
                    replacement._col, Series(parsed_null.copy())._col), name=name, device="cpu")
            replacements[name] = replacement
            # Text never equals a float, so every row changes except null -> null.
            after = data.tolist()
            for row in np.flatnonzero(parsed_null).tolist():
                after[row] = None
            before = list(originals)  # source nulls read as None, as scalar_values reports them
            for row in np.flatnonzero(nulls).tolist():
                before[row] = None
            changes[name] = [{"row": row, "column": name, "before": old, "after": new}
                             for row, (old, new) in enumerate(zip(before, after))
                             if old is not None or new is not None]
        result = transformed(self._frame, replacements, {"decimal": decimal, "thousands": thousands, "errors": errors},
                             owned=_owned, precomputed_changes=changes)
        result["failures"] = failures
        return result

    def resolve_duplicates(self, keys, priority=None, *, ascending=False, ties="first"):
        """Choose one row per key by priority (default highest), with null priorities last.

        priority may be one or several columns. Stable ties choose the first
        or last input row. Returned data keeps selected rows in input order;
        changes record each removed row and its retained counterpart.
        """
        if ties not in {"first", "last"}:
            raise ValueError("ties must be first or last")
        priorities = [] if priority is None else select_columns(self._frame, priority)
        directions = [ascending] * len(priorities) if isinstance(ascending, bool) else list(ascending)
        if len(directions) != len(priorities) or any(not isinstance(v, bool) for v in directions):
            raise ValueError("ascending must be bool or one bool per priority column")
        arrays = [scalar_values(self._frame, name) for name in priorities]
        selected, changes = [], []
        for key, rows in groups(key_rows(self._frame, keys)).items():
            ranked = list(rows if ties == "first" else reversed(rows))
            for values, asc in reversed(list(zip(arrays, directions))):
                present = [r for r in ranked if values[r] is not None]
                absent = [r for r in ranked if values[r] is None]
                ranked = sorted(present, key=lambda r: values[r], reverse=not asc) + absent
            winner = ranked[0]
            selected.append(winner)
            changes.extend({"row": row, "retained_row": winner, "key": key}
                           for row in rows if row != winner)
        return {"data": gather(self._frame, sorted(selected)), "changes": changes,
                "parameters": {"priority": priorities, "ascending": directions, "ties": ties}}

    def rare_categories(self, columns, *, min_count=2, min_fraction=0.0,
                        replacement="__OTHER__", reference=None, _owned=False):
        """Replace text categories below either threshold; nulls stay null.

        Counts/fractions are fitted on reference (default self), excluding
        nulls. Unseen categories have count zero. Replacement must not collide
        with a category in either input or reference.
        """
        positive_int(min_count, "min_count", zero=True)
        real(min_fraction, "min_fraction", low=0, high=1)
        if not isinstance(replacement, str):
            raise TypeError("replacement must be a string")
        reference = self._frame if reference is None else check_frame(reference)
        replacements, fitted = {}, {}
        for name in select_columns(self._frame, columns):
            values, baseline = _text(self._frame, name), _text(reference, name)
            counts = Counter(v for v in baseline if v is not None)
            if replacement in counts or replacement in values:
                raise ValueError("replacement collides with an existing category")
            total = sum(counts.values())
            def is_rare(v):
                return counts[v] < min_count or (counts[v] / total if total else 0) < min_fraction
            output = [replacement if v is not None and is_rare(v) else v for v in values]
            replacements[name] = series(output, name, kind="text")
            fitted[name] = dict(counts)
        return transformed(self._frame, replacements, {"counts": fitted, "min_count": min_count,
                           "min_fraction": min_fraction, "replacement": replacement}, owned=_owned)

    def winsorize(self, columns, *, quantiles=(0.01, 0.99), bounds=None, reference=None, _owned=False):
        """Cap finite numeric values using supplied bounds or reference quantiles.

        Nulls and infinities stay unchanged. Output columns are float64.
        parameters['bounds'] contains fitted bounds for reuse on other data.
        All-invalid reference columns have bounds=None and are left unchanged.
        """
        names = select_columns(self._frame, columns)
        if len(quantiles) != 2:
            raise ValueError("quantiles must contain two probabilities")
        low, high = [real(v, "quantile", low=0, high=1) for v in quantiles]
        if low > high:
            raise ValueError("Lower quantile cannot exceed upper quantile")
        if bounds is not None and reference is not None:
            raise ValueError("Specify bounds or reference, not both")
        if bounds is not None and (not isinstance(bounds, dict) or set(bounds) != set(names)):
            raise ValueError("bounds must map every selected column to a pair or None")
        reference = self._frame if reference is None else check_frame(reference)
        replacements, fitted = {}, {}
        for name in names:
            values, valid = numeric(self._frame, name)
            if bounds is not None:
                pair = bounds[name]
                if pair is not None:
                    if len(pair) != 2:
                        raise ValueError("Each bound must be a pair")
                    pair = [real(v, "bound") for v in pair]
                    if pair[0] > pair[1]:
                        raise ValueError("Lower bound cannot exceed upper bound")
            else:
                baseline, baseline_valid = numeric(reference, name)
                clean = baseline[baseline_valid].astype(np.float64)
                if clean.size:
                    scale = max(abs(clean)) or 1.0
                    pair = (np.quantile(clean / scale, [low, high]) * scale).tolist()
                else:
                    pair = None
            output = scalar_values(self._frame, name)
            if pair is not None:
                output = [min(max(v, pair[0]), pair[1]) if valid[i] else v for i, v in enumerate(output)]
            replacements[name] = series(output, name)
            fitted[name] = pair
        return transformed(self._frame, replacements, {"bounds": fitted}, owned=_owned)

    def fill_by_group(self, columns, by, *, method="median", fallback=None, reference=None, _owned=False):
        """Fill null numeric cells from finite reference group statistics.

        method is mean/median/min/max. Unseen or all-invalid groups use
        fallback; None leaves nulls unchanged. Existing infinities remain.
        Output columns are float64. Fitted statistics are included in parameters.
        """
        if method not in {"mean", "median", "min", "max"}:
            raise ValueError("method must be mean, median, min or max")
        if fallback is not None:
            real(fallback, "fallback")
        reference = self._frame if reference is None else check_frame(reference)
        names = select_columns(self._frame, columns)
        by = select_columns(self._frame, by)
        if set(names) & set(by):
            raise ValueError("Fill columns cannot also be group keys")
        keys = key_rows(self._frame, by)
        baseline_groups = groups(key_rows(reference, by))
        replacements, fitted = {}, {}
        for name in names:
            numeric(self._frame, name)
            values, valid = numeric(reference, name)
            stats = {}
            for key, rows in baseline_groups.items():
                clean = values[rows][valid[rows]].astype(np.float64)
                if clean.size:
                    if method == "mean":
                        value = math.fsum(v / len(clean) for v in clean)
                    elif method == "median":
                        ordered = sorted(clean.tolist())
                        middle = len(ordered) // 2
                        value = ordered[middle] if len(ordered) % 2 else ordered[middle - 1] / 2 + ordered[middle] / 2
                    else:
                        value = min(clean) if method == "min" else max(clean)
                    stats[key] = float(value)
            output = [stats.get(keys[row], fallback) if v is None else v
                      for row, v in enumerate(scalar_values(self._frame, name))]
            replacements[name] = series(output, name)
            fitted[name] = [{"key": key, "value": value} for key, value in stats.items()]
        return transformed(self._frame, replacements, {"method": method, "fallback": fallback, "statistics": fitted},
                           owned=_owned)
