"""Source-row lineage for an explicit filter, checked join and grouped sum."""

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
        """Trace an inner many-to-one join and sum by explicit, unique source keys.

        The predicate returns a boolean mask on the left frame. Null Series
        entries exclude rows. Group and value names refer to the joined output.
        Each source record is (status, right key, group key, contribution).
        """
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
        if value in by or f"{value}_sum" in by:
            raise ValueError("Value and output names must differ from group keys")
        group_keys = key_rows(frame, by, allow_null=False, precise_time=True)
        amounts, valid = numeric(frame, value)
        values = scalar_values(frame, value)
        if any(item is not None and not ok for item, ok in zip(values, valid)):
            raise ValueError("Non-null contributions must be finite")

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
        sums = [aggregate(records[key][3] for key in contributors[group]) for group in representatives]
        totals[f"{value}_sum"] = Series(np.asarray(sums, dtype="float64" if floating else "int64"))
        counts = Counter(row[0] for row in records.values())
        return WorkflowReport({"data": totals, "source_rows": records,
                               "contributors": dict(contributors),
                               "stage_counts": {stage: counts[stage] for stage in ("filtered", "unmatched", "matched")},
                               "parameters": {"by": by, "value": value, "on": on,
                                              "row_key": row_key, "right_key": right_key}},
                              name="grouped_sum_lineage")

    def compare_traces(self, before, after):
        """Compare two trace_grouped_sum reports, retaining before/after row evidence."""
        parameters = before["parameters"]
        if parameters != after["parameters"]:
            raise ValueError("Trace reports must use the same source, join, group and value columns")
        by, total = parameters["by"], f"{parameters['value']}_sum"
        old_data, new_data = before["data"], after["data"]
        old = dict(zip(key_rows(old_data, by, precise_time=True), scalar_values(old_data, total)))
        new = dict(zip(key_rows(new_data, by, precise_time=True), scalar_values(new_data, total)))
        changes = [{"group": group, "before": old.get(group), "after": new.get(group),
                    "delta": (new.get(group) or 0) - (old.get(group) or 0)}
                   for group in dict.fromkeys([*old, *new]) if old.get(group) != new.get(group)]
        old_rows, new_rows = before["source_rows"], after["source_rows"]
        rows = [{"row_key": key, "before": old_rows.get(key), "after": new_rows.get(key)}
                for key in dict.fromkeys([*old_rows, *new_rows])
                if old_rows.get(key) != new_rows.get(key)]
        return TraceComparison({"groups": changes, "changed_rows": rows,
                               "before_stages": before["stage_counts"],
                               "after_stages": after["stage_counts"]}, name="trace_comparison")
