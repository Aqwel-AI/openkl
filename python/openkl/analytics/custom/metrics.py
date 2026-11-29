"""Explain differences in means and rates between two populations."""

from collections import defaultdict
from bisect import bisect_left
from html import escape
from math import fsum

from ._utils import check_frame, columns, key_rows, numeric, real
from .reports import WorkflowReport


def _groups(frame, by, value):
    keys = key_rows(frame, by, allow_null=False, precise_time=True)
    values, valid = numeric(frame, value)
    groups = defaultdict(list)
    for i, key in enumerate(keys):
        if not valid[i]:
            raise ValueError("Metric values must be finite and non-null")
        groups[key].append(values[i].item())
    if not keys:
        raise ValueError("Both snapshots must contain observations")
    return {key: (len(rows), fsum(rows) / len(rows)) for key, rows in groups.items()}


class MetricFunctions:
    def contribution_chart(self, reference, *, by, value, title="Metric contribution"):
        """Render a self-contained waterfall with links to group-level evidence."""
        report = self.explain_mean_change(reference, by=by, value=value)
        effects = [{"label": "Within-group change", "value": report["within_effect"], "evidence": "within"},
                   {"label": "Population mix change", "value": report["mix_effect"], "evidence": "mix"}]
        effects.extend({"label": "Group " + ", ".join(map(str, row["group"])),
                        "value": row["delta"], "evidence": f"group-{i}"}
                       for i, row in enumerate(report["groups"]))
        peak = max((abs(item["value"]) for item in effects), default=0) or 1
        bars = "".join(
            f'<tr id="{escape(item["evidence"])}"><th><a href="#evidence-{escape(item["evidence"])}">'
            f'{escape(item["label"])}</a></th><td>{item["value"]:.6g}</td><td>'
            f'<span style="display:block;width:{abs(item["value"])/peak*100:.2f}%;min-width:1px;'
            f'background:{"#238636" if item["value"] >= 0 else "#cf222e"};height:1em"></span></td></tr>'
            for item in effects)
        details = "".join(
            f'<li id="evidence-{escape(item["evidence"])}"><a href="#{escape(item["evidence"])}">'
            f'{escape(item["label"])}</a>: {item["value"]:.6g}</li>' for item in effects)
        html = (f'<!doctype html><meta charset="utf-8"><title>{escape(title)}</title>'
                f'<h1>{escape(title)}</h1><p>{report["before"]:.6g} → {report["after"]:.6g} '
                f'(Δ {report["delta"]:.6g})</p><table><thead><tr><th>Contribution</th>'
                f'<th>Effect</th><th>Relative size</th></tr></thead><tbody>{bars}</tbody></table>'
                f'<h2>Evidence</h2><ul>{details}</ul>')
        return WorkflowReport({"before": report["before"], "after": report["after"],
                               "delta": report["delta"], "effects": effects,
                               "evidence": report["groups"], "html": html}, name="contribution_chart")

    def define_metric(self, name, *, value=None, aggregation="mean", by=None):
        """Create a portable metric definition that can be reused on any frame.

        Supported aggregations are ``sum``, ``mean``, ``count`` and ``rate``.
        A rate is the mean of a numeric 0/1 column. The returned plain mapping
        is safe to store in JSON/configuration and pass to ``evaluate_metric``.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string")
        if aggregation not in {"sum", "mean", "count", "rate"}:
            raise ValueError("aggregation must be sum, mean, count or rate")
        if aggregation == "count":
            if value is not None:
                raise ValueError("count does not accept a value column")
        elif not isinstance(value, str) or not value:
            raise ValueError("value must name a column")
        if by is not None:
            by = [by] if isinstance(by, str) else list(by)
            if not by or any(not isinstance(column, str) or not column for column in by):
                raise ValueError("by must contain column names")
        return {"name": name.strip(), "aggregation": aggregation,
                "value": value, "by": by}

    def evaluate_metric(self, definition):
        """Evaluate a definition returned by ``define_metric`` on this frame."""
        from ._utils import scalar_values

        if not isinstance(definition, dict) or set(definition) != {"name", "aggregation", "value", "by"}:
            raise TypeError("definition must be a metric mapping returned by define_metric")
        name, aggregation, value, by = (definition[k] for k in ("name", "aggregation", "value", "by"))
        if aggregation not in {"sum", "mean", "count", "rate"}:
            raise ValueError("Unknown metric aggregation")
        keys = [()] * len(self._frame) if by is None else key_rows(self._frame, by, allow_null=True, precise_time=True)
        groups = defaultdict(list)
        if aggregation == "count":
            for key in keys:
                groups[key].append(1)
        else:
            values, valid = numeric(self._frame, value)
            for i, key in enumerate(keys):
                if valid[i]:
                    number = values[i].item()
                    if aggregation == "rate" and number not in (0, 1):
                        raise ValueError("rate metric values must be 0 or 1")
                    groups[key].append(number)
        rows = [{"group": key, "value": (sum(items) if aggregation == "sum" else
                 len(items) if aggregation == "count" else fsum(items) / len(items) if items else None),
                 "observations": len(items)} for key, items in groups.items()]
        return WorkflowReport({"metric": name, "aggregation": aggregation, "groups": rows}, name="metric")

    def weighted_summary(self, value, weight, *, by=None, quantiles=(0.5,)):
        """Return weighted means and discrete weighted quantiles.

        Missing/nonfinite values and null weights are excluded. Negative or
        nonfinite weights raise an error. Zero-weight rows add no contribution.
        A quantile is the first value reaching the requested cumulative weight.
        """
        from ._utils import scalar_values

        values, valid = numeric(self._frame, value)
        numeric(self._frame, weight)
        weights = scalar_values(self._frame, weight)
        quantiles = [real(q, "quantile", low=0, high=1) for q in quantiles]
        keys = [()] * len(values) if by is None else key_rows(self._frame, by, allow_null=False,
                                                             precise_time=True)
        groups = defaultdict(list)
        excluded = defaultdict(int)
        for row, (key, weight_value) in enumerate(zip(keys, weights)):
            group = groups[key]
            if weight_value is not None:
                real(weight_value, "weight", low=0)
            if valid[row] and weight_value:
                group.append((values[row].item(), weight_value))
            else:
                excluded[key] += 1

        result = []
        for group, pairs in groups.items():
            summary = {"group": group, "included": len(pairs), "excluded": excluded[group]}
            if not pairs:
                result.append({**summary, "mean": None, "quantiles": {str(q): None for q in quantiles}})
                continue
            pairs.sort(key=lambda item: item[0])
            largest = max(weight for _, weight in pairs)
            normalized = [weight / largest for _, weight in pairs]
            total = fsum(normalized)
            mean = fsum(number * (weight / total) for (number, _), weight in zip(pairs, normalized))
            cumulative = []
            running = 0.0
            for weight in normalized:
                running += weight
                cumulative.append(running)
            quantile_values = {}
            for q in quantiles:
                position = len(pairs) - 1 if q == 1 else bisect_left(cumulative, q * total)
                quantile_values[str(q)] = pairs[min(position, len(pairs) - 1)][0]
            result.append({**summary, "mean": mean, "quantiles": quantile_values})
        return WorkflowReport({"groups": result}, name="weighted_summary")

    def explain_mean_change(self, reference, *, by, value):
        """Decompose a mean change into within-group and population-mix effects.

        For groups in both snapshots, use the average group weight and mean
        to split the effect symmetrically. For a new or removed group, assign
        its entire contribution to the mix effect. Use 0/1 values for rates.
        """
        before = check_frame(reference)
        after = self._frame
        by = columns(after, by)
        columns(before, by)
        if any(str(before[name].dtype) != str(after[name].dtype) for name in by):
            raise TypeError("Group key dtypes must match")
        old, new = _groups(before, by, value), _groups(after, by, value)
        old_count = sum(n for n, _ in old.values())
        new_count = sum(n for n, _ in new.values())
        rows = []
        for key in dict.fromkeys([*old, *new]):
            n0, m0 = old.get(key, (0, None))
            n1, m1 = new.get(key, (0, None))
            w0, w1 = n0 / old_count, n1 / new_count
            if m0 is not None and m1 is not None:
                within = ((w0 + w1) / 2) * (m1 - m0)
                mix = ((m0 + m1) / 2) * (w1 - w0)
            else:
                within = 0.0
                mix = w1 * (m1 or 0.0) - w0 * (m0 or 0.0)
            rows.append({"group": key, "before_count": n0, "after_count": n1,
                         "before_mean": m0, "after_mean": m1,
                         "within_effect": within, "mix_effect": mix, "delta": within + mix})
        old_mean = fsum(count / old_count * mean for count, mean in old.values())
        new_mean = fsum(count / new_count * mean for count, mean in new.values())
        rows.sort(key=lambda row: abs(row["delta"]), reverse=True)
        return WorkflowReport({"before": old_mean, "after": new_mean, "delta": new_mean - old_mean,
                               "within_effect": fsum(row["within_effect"] for row in rows),
                               "mix_effect": fsum(row["mix_effect"] for row in rows),
                               "groups": rows}, name="mean_change")
