"""Compound-key relationship checks and size-bounded, cardinality-checked joins."""

import numpy as np

from ._utils import (check_frame, column_view, columns as select_columns, ensure_valid_keys,
                     factor_keys, gather, join_positions, key_rows, nonfinite, positive_int,
                     require_scalar, scalar_values)
from .reports import WorkflowReport


def _join_counts(left, right, keys, how):
    if how not in {"inner", "left", "right", "outer"}:
        raise ValueError("how must be inner, left, right or outer")
    keys = select_columns(left, keys)
    select_columns(right, keys)
    for key in keys:
        if str(left[key].dtype) != str(right[key].dtype):
            raise TypeError(f"Join key dtype mismatch: {key}")
    views = [[column_view(frame, key) for key in keys] for frame in (left, right)]
    for columns in views:
        ensure_valid_keys(columns)
    left_codes, right_codes = factor_keys(views)
    n_codes = int(max(left_codes.max(initial=-1), right_codes.max(initial=-1))) + 1
    left_freq = np.bincount(left_codes, minlength=n_codes)
    right_freq = np.bincount(right_codes, minlength=n_codes)
    missing_left = right_freq[left_codes] == 0
    missing_right = left_freq[right_codes] == 0
    if len(left) * len(right) <= np.iinfo(np.int64).max:
        expected = int(right_freq[left_codes].sum())
    else:
        expected = sum(map(int, right_freq[left_codes]))
    if how in {"left", "outer"}:
        expected += int(np.count_nonzero(missing_left))
    if how in {"right", "outer"}:
        expected += int(np.count_nonzero(missing_right))
    return keys, left_codes, right_codes, left_freq, right_freq, missing_left, missing_right, expected


class RelationshipFunctions:
    def partitioned_merge(self, right, on, *, how="inner", max_partition_rows=100_000,
                          max_partitions=1024, **kwargs):
        """Execute a checked join in deterministic key partitions to cap intermediates."""
        from ._utils import gather, hash_fraction
        from ...core.dataframe import DataFrame
        import pyarrow as pa
        right = check_frame(right)
        positive_int(max_partition_rows, "max_partition_rows")
        positive_int(max_partitions, "max_partitions")
        if how not in {"inner", "left", "right", "outer"}:
            raise ValueError("how must be inner, left, right or outer")
        key_names = select_columns(self._frame, on)
        left_keys = key_rows(self._frame, key_names, allow_null=False, precise_time=True)
        right_keys = key_rows(right, key_names, allow_null=False, precise_time=True)
        left_counts, right_counts = {}, {}
        for key in left_keys:
            left_counts[key] = left_counts.get(key, 0) + 1
        for key in right_keys:
            right_counts[key] = right_counts.get(key, 0) + 1

        def bucket(key, count):
            return int(hash_fraction(key, 0) * 2**53) % count

        partitions = 1
        while True:
            totals = [0] * partitions
            for key, left_count in left_counts.items():
                right_count = right_counts.get(key, 0)
                if how == "inner":
                    rows = left_count * right_count
                elif how in {"left", "outer"}:
                    rows = left_count * max(1, right_count)
                else:
                    rows = left_count * right_count
                totals[bucket(key, partitions)] += rows
            if how in {"right", "outer"}:
                for key, count in right_counts.items():
                    if key not in left_counts:
                        totals[bucket(key, partitions)] += count
            if max(totals, default=0) <= max_partition_rows:
                break
            if partitions >= max_partitions:
                raise MemoryError("A hot join key exceeds max_partition_rows; resolve key skew or raise the partition budget")
            partitions = min(max_partitions, partitions * 2)

        left_bins, right_bins = [[] for _ in range(partitions)], [[] for _ in range(partitions)]
        for i, key in enumerate(left_keys):
            left_bins[bucket(key, partitions)].append(i)
        for i, key in enumerate(right_keys):
            right_bins[bucket(key, partitions)].append(i)
        results = []
        for left_rows, right_rows in zip(left_bins, right_bins):
            if not left_rows and not right_rows:
                continue
            a, b = gather(self._frame, left_rows), gather(right, right_rows)
            results.append(a.custom.checked_merge(b, key_names, how=how,
                                                  max_rows=max_partition_rows, **kwargs)["data"])
        if not results:
            return self._frame.custom.checked_merge(right, key_names, how=how,
                                                    max_rows=max_partition_rows, **kwargs)["data"]
        combined = pa.concat_tables([frame.to_arrow() for frame in results], promote_options="default")
        return DataFrame.from_arrow(combined)

    def top_k(self, column, k, *, largest=True, include_nulls=False):
        """Return the top or bottom K rows using bounded NumPy selection."""
        from ._utils import gather, scalar_values
        positive_int(k, "k", zero=True)
        if not isinstance(largest, bool) or not isinstance(include_nulls, bool):
            raise TypeError("largest and include_nulls must be bool")
        values = scalar_values(self._frame, column)
        valid = [i for i, v in enumerate(values) if v is not None]
        if not valid:
            chosen = []
        else:
            arr = np.asarray([values[i] for i in valid])
            count = min(k, len(valid))
            if count == 0:
                chosen = []
            elif count == len(valid):
                chosen = sorted(valid, key=values.__getitem__, reverse=largest)
            else:
                threshold_idx = len(arr) - count if largest else count - 1
                threshold = np.partition(arr, threshold_idx)[threshold_idx]
                chosen = [i for i in valid if values[i] >= threshold] if largest else [i for i in valid if values[i] <= threshold]
                chosen.sort(key=values.__getitem__, reverse=largest)
                chosen = chosen[:count]
        if include_nulls and len(chosen) < k:
            chosen.extend(i for i, value in enumerate(values) if value is None)
            chosen = chosen[:k]
        return gather(self._frame, chosen)

    def suggest_join_order(self, tables, joins, *, start=None):
        """Greedily order connected joins using row counts and key distinctness.

        ``joins`` entries are ``(left_index, right_index, left_key, right_key)``.
        Cardinalities are estimates from observed key counts; each suggested
        step reports the evidence and is not a replacement for join validation.
        """
        tables = [check_frame(table) for table in tables]
        if len(tables) < 2:
            raise ValueError("At least two tables are required")
        edges = []
        for edge in joins:
            if len(edge) != 4:
                raise ValueError("Each join must be (left_index, right_index, left_key, right_key)")
            a, b, ka, kb = edge
            if a == b or not (0 <= a < len(tables) and 0 <= b < len(tables)):
                raise ValueError("Join table indexes are invalid")
            ca, cb = key_rows(tables[a], ka, allow_null=False), key_rows(tables[b], kb, allow_null=False)
            da, db = len(set(ca)), len(set(cb))
            denominator = max(da, db, 1)
            estimate = len(ca) * len(cb) / denominator
            edges.append({"left": a, "right": b, "left_key": ka, "right_key": kb,
                          "estimated_rows": estimate, "left_distinct": da, "right_distinct": db})
        if start is None:
            start = min(range(len(tables)), key=lambda i: len(tables[i]))
        if isinstance(start, bool) or not isinstance(start, int) or not 0 <= start < len(tables):
            raise ValueError("start must be a valid table index")
        order, used, steps = [start], {start}, []
        while len(used) < len(tables):
            options = [edge for edge in edges if (edge["left"] in used) ^ (edge["right"] in used)]
            if not options:
                raise ValueError("Join graph is disconnected")
            edge = min(options, key=lambda item: (item["estimated_rows"],
                        len(tables[item["right"] if item["left"] in used else item["left"]])))
            next_table = edge["right"] if edge["left"] in used else edge["left"]
            used.add(next_table); order.append(next_table)
            steps.append({**edge, "add_table": next_table})
        return WorkflowReport({"order": order, "steps": steps,
                               "table_rows": [len(table) for table in tables]}, name="join_order")

    def discover_join_keys(self, right, *, left_columns=None, right_columns=None,
                           sample_rows=1000, max_pairs=1000, top_k=10):
        """Suggest single-column join keys using deterministic, evenly spaced samples.

        A low score can also mean the sampled records did not overlap. The
        suggestions are evidence for choosing a key, not cardinality checks.
        """
        from heapq import nlargest
        from re import sub

        left, right = self._frame, check_frame(right)
        left_names = select_columns(left, left_columns)
        right_names = select_columns(right, right_columns)
        positive_int(sample_rows, "sample_rows")
        positive_int(max_pairs, "max_pairs")
        positive_int(top_k, "top_k")
        if len(left_names) * len(right_names) > max_pairs:
            raise ValueError("Too many column pairs. Select fewer candidate columns.")

        def sample(frame, names):
            count = min(sample_rows, len(frame))
            rows = [i * len(frame) // count for i in range(count)]
            result = {}
            for name in names:
                try:
                    values = key_rows(gather(frame[[name]], rows), name, precise_time=True)
                except TypeError:
                    continue  # nested and other unsupported columns are not candidates
                valid = [key for key in values if key[0] is not None and not nonfinite(key[0])]
                if valid:
                    result[name] = str(frame[name].dtype), set(valid), len(valid)
            return result

        def candidates(lhs, rhs):
            for a, (left_dtype, left_keys, left_count) in lhs.items():
                for b, (right_dtype, right_keys, right_count) in rhs.items():
                    if left_dtype != right_dtype:
                        continue
                    overlap = len(left_keys & right_keys)
                    if not overlap:
                        continue
                    left_unique = len(left_keys) / left_count
                    right_unique = len(right_keys) / right_count
                    common_fraction = overlap / min(len(left_keys), len(right_keys))
                    similar_name = sub(r"[^\w]|_", "", a.casefold()) == sub(r"[^\w]|_", "", b.casefold())
                    score = 0.70 * common_fraction + 0.25 * max(left_unique, right_unique) + 0.05 * similar_name
                    yield {"left": a, "right": b, "score": score, "overlapping_values": overlap,
                           "left_unique_fraction": left_unique, "right_unique_fraction": right_unique,
                           "similar_name": similar_name}

        matches = nlargest(top_k, candidates(sample(left, left_names), sample(right, right_names)),
                           key=lambda item: item["score"])
        return WorkflowReport({"candidates": matches, "left_sample_rows": min(sample_rows, len(left)),
                               "right_sample_rows": min(sample_rows, len(right))}, name="join_key_discovery")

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

    def join_preview(self, right, on, *, how="inner", max_examples=10):
        """Compute the exact output size without allocating any output row indices."""
        from heapq import nlargest

        right = check_frame(right)
        positive_int(max_examples, "max_examples", zero=True)
        keys, left_codes, _, left_freq, right_freq, missing_left, missing_right, expected = (
            _join_counts(self._frame, right, on, how))
        heavy = np.flatnonzero((left_freq > 1) & (right_freq > 1))
        top = nlargest(max_examples, map(int, heavy), key=lambda code: int(left_freq[code]) * int(right_freq[code]))
        examples = []
        if top:
            representatives = dict.fromkeys(top)
            for position, code in enumerate(left_codes):
                if code in representatives and representatives[code] is None:
                    representatives[code] = position
            samples = gather(self._frame[keys], [representatives[code] for code in top])
            for code, key in zip(top, key_rows(samples, keys, precise_time=True)):
                examples.append({"key": key, "left_rows": int(left_freq[code]),
                                 "right_rows": int(right_freq[code]),
                                 "output_rows": int(left_freq[code]) * int(right_freq[code])})
        missing_left, missing_right = np.flatnonzero(missing_left), np.flatnonzero(missing_right)
        return WorkflowReport({"rows": expected, "many_to_many_keys": len(heavy),
                               "expansion_examples": examples,
                               "unmatched_left_count": len(missing_left),
                               "unmatched_right_count": len(missing_right),
                               "unmatched_left_sample": missing_left[:max_examples],
                               "unmatched_right_sample": missing_right[:max_examples]},
                              name="join_preview")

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
        policies = {"one_to_one", "one_to_many", "many_to_one", "many_to_many"}
        if validate not in policies:
            raise ValueError("Unknown join cardinality")
        positive_int(max_rows, "max_rows", zero=True)
        if isinstance(suffixes, str) or len(suffixes) != 2 or any(not isinstance(s, str) for s in suffixes):
            raise ValueError("suffixes must be a pair of strings")
        keys, left_codes, right_codes, left_freq, right_freq, _, _, expected = (
            _join_counts(self._frame, right, on, how))
        if validate in {"one_to_one", "one_to_many"} and len(left_freq) and left_freq.max() > 1:
            raise ValueError("Left keys violate join cardinality")
        if validate in {"one_to_one", "many_to_one"} and len(right_freq) and right_freq.max() > 1:
            raise ValueError("Right keys violate join cardinality")
        if expected > max_rows:
            raise ValueError(f"Join would create {expected} rows, exceeding max_rows={max_rows}")
        left_positions, right_positions, unmatched_left, unmatched_right = join_positions(left_codes, right_codes, how)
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
