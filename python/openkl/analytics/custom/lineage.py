"""Source-row lineage for explicit filters, checked joins and grouped metrics."""

from collections import Counter, defaultdict
import math

import numpy as np

from ._utils import check_frame, columns, gather, key_rows, numeric, scalar_values
from .reports import WorkflowReport
from .audit_view import TraceComparison


class LineageFunctions:
    def plan_backfill(self, changed_inputs, dependencies, *, partitions=None):
        """Find transitive downstream datasets affected by changed inputs.

        ``dependencies`` maps each output dataset to its input dataset names.
        Optional ``partitions`` maps changed inputs to affected partition IDs;
        when omitted, impacted outputs are scheduled as full rebuilds.
        """
        if not isinstance(dependencies, dict) or not isinstance(changed_inputs, (list, tuple, set)):
            raise TypeError("dependencies must map output names to input-name sequences")
        dependents = {}
        for output, inputs in dependencies.items():
            if not isinstance(output, str) or not isinstance(inputs, (list, tuple, set)):
                raise TypeError("Each dependency entry must map a dataset name to input names")
            for source in inputs:
                dependents.setdefault(source, set()).add(output)
        affected = set(changed_inputs)
        queue = list(affected)
        while queue:
            source = queue.pop(0)
            for output in dependents.get(source, ()):
                if output not in affected:
                    affected.add(output); queue.append(output)
        impacted = sorted(affected - set(changed_inputs))
        partition_map = partitions or {}
        entries = []
        for output in impacted:
            ancestors = set()
            stack = [output]
            seen = set()
            while stack:
                node = stack.pop()
                if node in seen:
                    continue
                seen.add(node)
                if node in changed_inputs:
                    ancestors.add(node)
                stack.extend(dependencies.get(node, ()))
            specified = [partition_map[src] for src in ancestors if src in partition_map]
            entries.append({"dataset": output, "changed_ancestors": sorted(ancestors),
                            "partitions": sorted({p for group in specified for p in group}, key=repr)
                            if specified else None,
                            "scope": "partitions" if specified else "full"})
        return WorkflowReport({"changed_inputs": sorted(changed_inputs), "rebuild": entries}, name="backfill_plan")
    def trace_grouped_sum(self, right, *, row_key, right_key, on, by, value,
                          predicate, max_rows=1_000_000):
        """Trace a grouped sum through a filter and inner many-to-one join."""
        return self.trace_grouped_metric(
            right, row_key=row_key, right_key=right_key, on=on, by=by,
            value=value, predicate=predicate, aggregation="sum", max_rows=max_rows)

    def trace_grouped_metric(self, right, *, row_key, right_key, on, by, value,
                             predicate, aggregation="sum", max_rows=1_000_000):
        """Trace sums, means or binary rates using explicit unique source keys.

        Predicates exclude nulls; means and rates skip null values. Rates require
        non-null matched values to be 0 or 1 and are fractions, not percentages.
        Each source record retains (status, joined source key, group, raw value).
        The join is inner many-to-one. Missing groups and all-null mean/rate
        groups have undefined means/rates, not a zero baseline.
        """
        if not isinstance(aggregation, str) or aggregation not in ("sum", "mean", "rate"):
            raise ValueError("aggregation must be sum, mean or rate")
        left = self._frame
        right = check_frame(right)
        row_key, right_key = columns(left, row_key), columns(right, right_key)
        on = columns(left, on)
        left_keys = key_rows(left, row_key, allow_null=False, precise_time=True)
        right_keys = key_rows(right, right_key, allow_null=False, precise_time=True)
        if len(set(left_keys)) != len(left_keys) or len(set(right_keys)) != len(right_keys):
            raise ValueError("Source row keys must be unique")

        mask = predicate(left) if callable(predicate) else predicate
        from ...core.series import Series

        values = np.asarray(mask.to_numpy() if isinstance(mask, Series) else mask)
        if values.shape != (len(left),) or values.dtype.kind not in "biu" or not np.isin(values, [0, 1]).all():
            raise ValueError("Predicate must provide one boolean per left row")
        selected_mask = values.astype(bool)
        if isinstance(mask, Series):
            selected_mask &= ~np.asarray(mask.is_null().to_numpy(), dtype=bool)
        selected = np.flatnonzero(selected_mask)
        joined = gather(left, selected).custom.checked_merge(right, on, max_rows=max_rows)
        frame = joined["data"]
        by = columns(frame, by)
        if value in by or f"{value}_{aggregation}" in by:
            raise ValueError("Value and output names must differ from group keys")
        group_keys = key_rows(frame, by, allow_null=False, precise_time=True)
        amounts, valid = numeric(frame, value)
        values = scalar_values(frame, value)
        if any(item is not None and not ok for item, ok in zip(values, valid)):
            raise ValueError("Non-null contributions must be finite")

        if aggregation == "rate" and any(item is not None and item not in (0, 1) for item in values):
            raise ValueError("Rate values must be 0, 1 or null")

        records = dict.fromkeys(left_keys, ("filtered", None, None, None))
        contributors = defaultdict(list)
        representatives = {}
        for row in selected:
            records[left_keys[row]] = ("unmatched", None, None, None)
        matches = zip(joined["left_positions"], joined["right_positions"], group_keys, values)
        for position, (lpos, rpos, group, amount) in enumerate(matches):
            representatives.setdefault(group, position)
            source_key = left_keys[selected[lpos]]
            records[source_key] = ("matched", right_keys[rpos], group, amount)
            if amount is not None:
                contributors[group].append(source_key)

        totals = gather(frame[by], list(representatives.values()))
        floating = amounts.dtype.kind == "f"
        aggregate = math.fsum if floating else sum
        counts_by_group = {group: len(contributors[group]) for group in representatives}
        if aggregation == "sum":
            results = [aggregate(records[key][3] for key in contributors[group]) for group in representatives]
        else:
            # Dividing first avoids an overflowing intermediate sum for finite means.
            results = [math.fsum(records[key][3] / counts_by_group[group] for key in contributors[group])
                       if counts_by_group[group] else float("nan") for group in representatives]
        totals[f"{value}_{aggregation}"] = Series(np.asarray(
            results, dtype="float64" if floating or aggregation != "sum" else "int64"))
        counts = Counter(row[0] for row in records.values())
        parameters = {"by": by, "value": value, "on": on, "row_key": row_key, "right_key": right_key}
        result = {"data": totals, "source_rows": records, "contributors": dict(contributors),
                  "stage_counts": {stage: counts[stage] for stage in ("filtered", "unmatched", "matched")},
                  "parameters": parameters}
        if aggregation != "sum":
            parameters["aggregation"] = aggregation
            result["group_counts"] = counts_by_group
        return WorkflowReport(result, name=f"grouped_{aggregation}_lineage")

    def compare_traces(self, before, after):
        """Compare compatible grouped metrics with raw and allocated row evidence.

        For means/rates, unchanged rows can have changed allocations when the
        denominator changes. A missing/all-null group has an undefined metric;
        its delta is None rather than an assumed zero baseline.
        """
        parameters = before["parameters"]
        if parameters != after["parameters"]:
            raise ValueError("Trace reports must use the same source, join, group, value and aggregation")
        aggregation = parameters.get("aggregation", "sum")
        by, total = parameters["by"], f"{parameters['value']}_{aggregation}"
        old_data, new_data = before["data"], after["data"]
        old = dict(zip(key_rows(old_data, by, precise_time=True), scalar_values(old_data, total)))
        new = dict(zip(key_rows(new_data, by, precise_time=True), scalar_values(new_data, total)))
        changes = []
        for group in dict.fromkeys([*old, *new]):
            if old.get(group) == new.get(group) and (aggregation == "sum" or (group in old) == (group in new)):
                continue
            undefined = aggregation != "sum" and (old.get(group) is None or new.get(group) is None)
            item = {"group": group, "before": old.get(group), "after": new.get(group),
                    "delta": None if undefined else (new.get(group) or 0) - (old.get(group) or 0)}
            if aggregation != "sum":
                item.update(before_count=before["group_counts"].get(group, 0),
                            after_count=after["group_counts"].get(group, 0))
            changes.append(item)
        old_rows, new_rows = before["source_rows"], after["source_rows"]
        rows = []
        for key in dict.fromkeys([*old_rows, *new_rows]):
            left, right = old_rows.get(key), new_rows.get(key)
            entry = {"row_key": key, "before": left, "after": right}
            if aggregation != "sum":
                allocations = []
                groups = dict.fromkeys(record[2] for record in (left, right)
                                       if record and record[2] is not None)
                for group in groups:
                    values = []
                    for record, trace in ((left, before), (right, after)):
                        count = trace["group_counts"].get(group, 0)
                        values.append(None if not count else
                                      record[3] / count if record and record[0] == "matched" and
                                      record[2] == group and record[3] is not None else 0)
                    allocations.append({"group": group, "before": values[0], "after": values[1],
                                        "delta": None if None in values else values[1] - values[0]})
                entry["allocations"] = allocations
                entry["denominator_only"] = left == right
                if left == right and not any(a["before"] != a["after"] for a in allocations):
                    continue
            elif left == right:
                continue
            rows.append(entry)
        result = {"groups": changes, "changed_rows": rows,
                               "aggregation": aggregation, "value": parameters["value"],
                               "before_stages": before["stage_counts"],
                               "after_stages": after["stage_counts"]}
        if aggregation != "sum":
            result.update(before_counts=before["group_counts"], after_counts=after["group_counts"])
        return TraceComparison(result, name="trace_comparison")
