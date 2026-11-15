"""Compound-key relationship checks and size-bounded, cardinality-checked joins."""

import numpy as np

from ._utils import (check_frame, column_view, columns as select_columns, ensure_valid_keys,
                     factor_keys, join_positions, key_rows, nonfinite, positive_int,
                     require_scalar, scalar_values)
from .reports import WorkflowReport


class RelationshipFunctions:
    def validate_unique(self, keys, *, allow_null=False):
        """Report every member of duplicate compound keys; reject null/nonfinite keys by default."""
        if not isinstance(allow_null, bool):
            raise TypeError("allow_null must be bool")
        all_keys = key_rows(self._frame, keys)
        failures, selected = [], {}
        for row, key in enumerate(all_keys):
            invalid = any(nonfinite(v) or v is None and not allow_null for v in key)
            if invalid:
                failures.append({"row": row, "key": key, "rule": "invalid_key"})
            else:
                selected.setdefault(key, []).append(row)
        duplicates = [{"key": key, "rows": rows, "count": len(rows)}
                      for key, rows in selected.items() if len(rows) > 1]
        failures.extend({"row": row, "key": item["key"], "rule": "duplicate"}
                        for item in duplicates for row in item["rows"])
        return WorkflowReport({"passed": not failures, "failures": sorted(failures, key=lambda v: v["row"]),
                               "duplicates": duplicates}, name="unique_keys")

    def validate_foreign_keys(self, parent, keys, parent_keys=None, *, allow_null=True,
                              require_unique_parent=True):
        """Report orphan child keys; any-null child keys are exempt when allow_null=True.

        Reference keys must be finite/non-null and, by default, unique. Reference
        ambiguity raises ValueError instead of silently validating against it.
        """
        parent = check_frame(parent)
        if not isinstance(allow_null, bool) or not isinstance(require_unique_parent, bool):
            raise TypeError("Null/uniqueness policies must be bool")
        keys = select_columns(self._frame, keys)
        parent_keys = select_columns(parent, keys if parent_keys is None else parent_keys)
        if len(keys) != len(parent_keys):
            raise ValueError("Child and parent keys must have the same arity")
        baseline = key_rows(parent, parent_keys, allow_null=False)
        if require_unique_parent and len(set(baseline)) != len(baseline):
            raise ValueError("Parent keys are not unique")
        known, failures, exempt = set(baseline), [], 0
        for row, key in enumerate(key_rows(self._frame, keys)):
            if any(nonfinite(v) for v in key):
                reason = "nonfinite_key"
            elif any(v is None for v in key):
                if allow_null:
                    exempt += 1
                    continue
                reason = "null_key"
            elif key not in known:
                reason = "orphan_key"
            else:
                continue
            failures.append({"row": row, "key": key, "rule": reason})
        return WorkflowReport({"passed": not failures, "failures": failures,
                               "checked_rows": len(self._frame) - exempt, "exempt_rows": exempt}, name="foreign_keys")

    def validate_required_when(self, columns, condition, *, name="required_when"):
        """Require selected values where a boolean mask/callable is true; null conditions fail."""
        names = select_columns(self._frame, columns)
        mask = condition(self._frame) if callable(condition) else condition
        checked = self._frame.custom.validate_rules({name: mask})
        inactive = {item["row"] for item in checked["failures"]}
        failures = [{"row": item["row"], "column": None, "rule": name, "reason": "null_condition"}
                    for item in checked["failures"] if item["reason"] == "null"]
        for column in names:
            failures.extend({"row": row, "column": column, "rule": name, "reason": "required_missing"}
                            for row, value in enumerate(scalar_values(self._frame, column))
                            if row not in inactive and value is None)
        return WorkflowReport({"passed": not failures, "failures": failures}, name=name)

    def checked_merge(self, right, on, *, how="inner", validate="many_to_one",
                      suffixes=("_x", "_y"), max_rows=1000000):
        """Join compound keys after checking cardinality, dtype agreement and exact output size.

        how: inner/left/right/outer. validate: one_to_one/one_to_many/
        many_to_one/many_to_many. Null/nonfinite keys are rejected. Traversal
        follows left input order, then unmatched right rows. Missing payloads
        receive real validity masks; outer keys are coalesced from both sides.
        """
        from... import _openkl
        from...core.dataframe import DataFrame
        from...core.series import Series
        if not getattr(_openkl, "_gather_preserves_nulls", False):
            raise RuntimeError("checked_merge requires the rebuilt null-preserving native extension")
        right = check_frame(right)
        if how not in {"inner", "left", "right", "outer"}:
            raise ValueError("how must be inner, left, right or outer")
        policies = {"one_to_one", "one_to_many", "many_to_one", "many_to_many"}
        if validate not in policies:
            raise ValueError("Unknown join cardinality")
        positive_int(max_rows, "max_rows", zero=True)
        if isinstance(suffixes, str) or len(suffixes) != 2 or any(not isinstance(s, str) for s in suffixes):
            raise ValueError("suffixes must be a pair of strings")
        keys = select_columns(self._frame, on)
        select_columns(right, keys)
        for key in keys:
            if str(self._frame[key].dtype) != str(right[key].dtype):
                raise TypeError(f"Join key dtype mismatch: {key}")
        left_views = [column_view(self._frame, key) for key in keys]
        right_views = [column_view(right, key) for key in keys]
        ensure_valid_keys(left_views)
        ensure_valid_keys(right_views)
        left_codes, right_codes = factor_keys([left_views, right_views])
        n_codes = int(max(left_codes.max(initial=-1), right_codes.max(initial=-1))) + 1 if len(left_codes) or len(right_codes) else 0
        left_freq = np.bincount(left_codes, minlength=n_codes) if n_codes else np.empty(0, dtype=np.int64)
        right_freq = np.bincount(right_codes, minlength=n_codes) if n_codes else np.empty(0, dtype=np.int64)
        if validate in {"one_to_one", "one_to_many"} and len(left_freq) and left_freq.max() > 1:
            raise ValueError("Left keys violate join cardinality")
        if validate in {"one_to_one", "many_to_one"} and len(right_freq) and right_freq.max() > 1:
            raise ValueError("Right keys violate join cardinality")
        left_positions, right_positions, unmatched_left, unmatched_right = join_positions(left_codes, right_codes, how)
        expected = int(right_freq[left_codes].sum()) if len(left_codes) else 0
        if how in {"left", "outer"}:
            expected += len(unmatched_left)
        if how in {"right", "outer"}:
            expected += len(unmatched_right)
        if expected > max_rows:
            raise ValueError(f"Join would create {expected} rows, exceeding max_rows={max_rows}")
        overlap = (set(self._frame.columns) & set(right.columns)) - set(keys)
        left_names = {name: name + suffixes[0] if name in overlap else name for name in self._frame.columns}
        right_names = {name: name + suffixes[1] if name in overlap else name for name in right.columns if name not in keys}
        outputs = list(left_names.values()) + list(right_names.values())
        if len(outputs) != len(set(outputs)):
            raise ValueError("Join suffixes produce duplicate output column names")
        for frame in (self._frame, right):
            for column in frame.columns:
                require_scalar(frame, column)
        # Missing rows (-1) become the native gather's null sentinel, 2**64 - 1.
        left_positions = np.asarray(left_positions, dtype=np.int64)
        right_positions = np.asarray(right_positions, dtype=np.int64)
        left_index = np.where(left_positions >= 0, left_positions, -1).astype(np.uint64)
        right_index = np.where(right_positions >= 0, right_positions, -1).astype(np.uint64)
        data = {}
        for name, output in left_names.items():
            if name in keys:
                # Keys are non-null and dtypes agree. Rows without a left match
                # (right/outer joins) take the key from the right side.
                dtype = self._frame[name].dtype
                left_col, right_col = self._frame[name]._col, right[name]._col
                if str(dtype).startswith("CategoricalDtype"):
                    # Category lists may differ per side; decode through NumPy.
                    values = np.concatenate([self._frame[name].to_numpy(), right[name].to_numpy()])
                    indices = np.where(left_positions >= 0, left_positions, len(self._frame) + right_positions)
                    selected = np.ascontiguousarray(values[indices])
                    data[output] = Series(selected, dtype=dtype, name=output, device="cpu")
                elif len(left_positions) == 0 or left_positions.min() >= 0:
                    data[output] = Series(_openkl.take(left_col, left_index), name=output)
                else:
                    both = _openkl.concat_tables([_openkl.Table([left_col]), _openkl.Table([right_col])])
                    combined = np.where(left_positions >= 0, left_positions,
                                        len(self._frame) + right_positions).astype(np.uint64)
                    data[output] = Series(_openkl.take(both, combined).get_column(0), name=output)
            else:
                data[output] = Series(_openkl.take(self._frame[name]._col, left_index), name=output)
        for name, output in right_names.items():
            data[output] = Series(_openkl.take(right[name]._col, right_index), name=output)
        return WorkflowReport({"data": DataFrame(data, device="cpu"), "rows": expected,
                               "unmatched_left": unmatched_left, "unmatched_right": unmatched_right,
                               "left_positions": np.asarray(left_positions, dtype=np.int64),
                               "right_positions": np.asarray(right_positions, dtype=np.int64),
                               "parameters": {"on": keys, "how": how, "validate": validate}}, name="checked_merge")
