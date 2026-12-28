"""Notebook and standalone HTML views of an OpenKL trace comparison."""

from collections import defaultdict
from html import escape
from pathlib import Path
from uuid import uuid4

from ._utils import positive_int
from .reports import WorkflowReport


def _format(value):
    if value is None:
        return "—"
    return escape(str(value))


def _group_label(group):
    return " / ".join(_format(value) for value in group) if isinstance(group, tuple) else _format(group)


class TraceComparison(WorkflowReport):
    """A trace comparison with expandable source evidence for each affected group."""

    def to_html(self, path=None, *, max_examples=25, show_keys=True, show_values=True):
        """Render a standalone audit view. Disable source keys/values before sharing."""
        page = ("<!doctype html><html lang='en'><meta charset='utf-8'>"
                "<meta name='viewport' content='width=device-width, initial-scale=1'>"
                "<title>OpenKL trace comparison</title><body>" +
                self._render(max_examples, show_keys, show_values) + "</body></html>")
        if path is not None:
            Path(path).write_text(page, encoding="utf-8")
        return page

    def _repr_html_(self):
        return self._render(25, True, True)

    def _render(self, max_examples, show_keys, show_values):
        positive_int(max_examples, "max_examples", zero=True)
        if not isinstance(show_keys, bool) or not isinstance(show_values, bool):
            raise TypeError("Visibility options must be bool")
        by_group = defaultdict(lambda: defaultdict(list))
        totals = defaultdict(int)
        deltas = defaultdict(int)
        for change in self["changed_rows"]:
            old, new = change["before"], change["after"]
            old_status, new_status = old[0] if old else "absent", new[0] if new else "absent"
            reason = "denominator changed" if change.get("denominator_only") else f"{old_status} → {new_status}"
            groups = {record[2] for record in (old, new) if record and record[2] is not None}
            for group in groups or {None}:
                index = group, reason
                totals[index] += 1
                delta = self._delta(change, group)
                deltas[index] = None if delta is None or deltas[index] is None else deltas[index] + delta
                if len(by_group[group][reason]) < max_examples:
                    by_group[group][reason].append(change)

        view_id = "okl-trace-" + uuid4().hex
        aggregation = self.get("aggregation", "sum")
        metric = self.get("value", "Metric")
        row_caption = "changed source rows" if aggregation == "sum" else "rows with changed evidence or allocation"
        parts = [f"<section id='{view_id}' class='okl-trace'>",
                 "<header class='okl-hero'><p class='okl-eyebrow'>OPENKL / CHANGE INTELLIGENCE</p>"
                 "<h2>Understand what changed.</h2><p>From a metric movement to the source evidence behind it.</p>",
                 f"<span class='okl-badge'>{_format(metric)} · {_format(aggregation)}</span></header>",
                 "<div class='okl-stats'>",
                 f"<div><span>Changed groups</span><strong>{len(self['groups'])}</strong></div>",
                 f"<div><span>Rows to investigate</span><strong>{len(self['changed_rows'])}</strong></div>",
                 f"<div><span>Comparison</span><strong>{_format(aggregation.title())}</strong></div></div>",
                 f"<p>{len(self['groups'])} changed totals · {len(self['changed_rows'])} {row_caption}</p>"]
        if aggregation != "sum":
            parts.append("<aside class='okl-note'><strong>How attribution works</strong> "
                         "Each matched non-null value is divided by its group's non-null count in that snapshot. "
                         "Unchanged rows can have changed allocations when that count changes. "
                         "Allocations reconcile to the metric delta, subject to floating-point rounding. "
                         "A missing or all-null group's metric and comparison delta are undefined (—). "
                         "Rates are fractions: 0.01 equals one percentage point.</aside>")
        parts.append(self._overview(view_id))
        parts.append("<p>Explore a group, then a transition, then its source evidence. "
                     "Filtered rows fail the predicate; unmatched rows pass it but have no join match.</p>")
        parts.append("<div class='okl-scroll'><table><caption>Source outcomes before and after</caption>"
                     "<thead><tr><th>Outcome</th><th>Before</th><th>After</th></tr></thead><tbody>")
        for stage in ("filtered", "unmatched", "matched"):
            parts.append(f"<tr><th>{stage}</th><td>{_format(self['before_stages'].get(stage, 0))}</td>"
                         f"<td>{_format(self['after_stages'].get(stage, 0))}</td></tr>")
        parts.append("</tbody></table></div><div class='okl-toolbar'><label>Search groups or visible evidence "
                     "<input type='search' data-search placeholder='Search this report'></label> "
                     "<label>Transition <select data-reason><option value=''>All transitions</option>")
        for reason in sorted({reason for reasons in by_group.values() for reason in reasons}):
            parts.append(f"<option>{escape(reason)}</option>")
        parts.append("</select></label> <button type='button' data-expand>Expand all</button> "
                     "<button type='button' data-collapse>Collapse all</button></div>"
                     "<p>Search covers the displayed examples only; counts include all changed rows.</p>"
                     "<p data-results role='status' aria-live='polite'></p>")
        changed = {entry["group"]: entry for entry in self["groups"]}
        for group_number, group in enumerate(dict.fromkeys([*changed, *by_group])):
            item = changed.get(group)
            heading = "Changes outside a group" if group is None else _group_label(group)
            if item is not None:
                heading += f" · {_format(item['before'])} → {_format(item['after'])} (delta {_format(item['delta'])})"
            parts.append(f"<details data-group id='{view_id}-group-{group_number}'><summary tabindex='0'>{heading}</summary>")
            if item is not None and "before_count" in item:
                parts.append(f"<p>Non-null count: {_format(item['before_count'])} → {_format(item['after_count'])}</p>")
            if item is None and group is not None and aggregation != "sum":
                old_count = self.get("before_counts", {}).get(group, 0)
                new_count = self.get("after_counts", {}).get(group, 0)
                parts.append(f"<p>Non-null count: {_format(old_count)} → {_format(new_count)}</p>")
            for reason, examples in by_group[group].items():
                # The transition subtotal includes all rows, including undisplayed examples.
                delta = deltas[group, reason]
                subtotal = f" · contribution delta {_format(delta)}" if show_values else ""
                parts.append(f"<details data-transition='{escape(reason, quote=True)}'>"
                             f"<summary>{escape(reason)} ({totals[group, reason]}){subtotal}</summary><ul>")
                for entry in examples:
                    key = _format(entry["row_key"]) if show_keys else "Source row"
                    values = ""
                    if show_values:
                        old, new = entry["before"], entry["after"]
                        values = (f" · contribution {_format(self._amount(entry, group, 'before'))} → "
                                  f"{_format(self._amount(entry, group, 'after'))} · delta "
                                  f"{_format(self._delta(entry, group))}")
                    evidence = ""
                    for label, record in (("Before", entry["before"]), ("After", entry["after"])):
                        status = record[0] if record else "absent"
                        context = f" · group {_format(record[2])}" if record and record[2] is not None else ""
                        if show_values and record and aggregation != "sum":
                            context += f" · raw value {_format(record[3])}"
                        if show_keys and record and record[1] is not None:
                            context += f" · joined source {_format(record[1])}"
                        evidence += f"<li>{label}: {escape(status)}{context}</li>"
                    parts.append(f"<li>{key}{values}<ul>{evidence}</ul></li>")
                parts.append("</ul>")
                remaining = totals[group, reason] - len(examples)
                if remaining:
                    parts.append(f"<p>{remaining} more rows</p>")
                parts.append("</details>")
            parts.append("</details>")
        if not changed and not by_group:
            parts.append("<p>No changes between these snapshots.</p>")
        parts.append(_STYLE)
        parts.append(_SCRIPT.replace("__VIEW_ID__", view_id))
        parts.append("</section>")
        return "".join(parts)

    @classmethod
    def _amount(cls, entry, group, side):
        if "allocations" in entry:
            for allocation in entry["allocations"]:
                if allocation["group"] == group:
                    return allocation[side]
        return cls._contribution(entry[side], group)

    @classmethod
    def _delta(cls, entry, group):
        before, after = cls._amount(entry, group, "before"), cls._amount(entry, group, "after")
        return None if before is None or after is None else after - before

    @staticmethod
    def _contribution(record, group):
        return (record[3] if record and record[0] == "matched" and
                record[2] == group and record[3] is not None else 0)

    def _overview(self, view_id):
        groups = self["groups"]
        defined = [abs(item["delta"]) for item in groups if item["delta"] is not None]
        maximum = max(defined, default=0) or 1
        parts = ["<div data-overview class='okl-overview'><h3>Changes at a glance</h3>"
                 "<p>Bars share a scale. Select a group to inspect its evidence.</p>"]
        if not groups:
            parts.append("<p>No aggregate movements. Source evidence below may still have changed.</p>")
        ranked = sorted(enumerate(groups), key=lambda pair: (pair[1]["delta"] is None,
                        -abs(pair[1]["delta"] or 0)))
        # The overview never omits changed groups, even when row examples are limited.
        for index, item in ranked:
            delta = item["delta"]
            width = 0 if delta is None else abs(delta) / maximum * 100
            direction = "undefined" if delta is None else "increase" if delta >= 0 else "decrease"
            label = "—" if delta is None else f"{delta:+.6g}" if isinstance(delta, float) else f"{delta:+}"
            parts.append(f"<a class='okl-movement' href='#{view_id}-group-{index}' data-jump>"
                         f"<span class='okl-group-label'>{_group_label(item['group'])}</span>"
                         f"<span class='okl-track'><span class='{direction}' style='width:{width:.3f}%'></span></span>"
                         f"<span class='okl-delta' title='Exact delta: {_format(delta)}'>{escape(label)}</span></a>")
        parts.append("</div>")
        return "".join(parts)


_STYLE = """<style>
.okl-trace {--okl-ink:#152c3c;--okl-muted:#526576;--okl-line:#d9e3e8; font:15px/1.6 system-ui,sans-serif;max-width:1120px;margin:auto;padding:clamp(16px,4vw,48px);color:var(--okl-ink);background:#f6f9fb;border-radius:20px}
.okl-trace * {box-sizing:border-box}
.okl-trace .okl-hero {border-bottom:1px solid var(--okl-line);padding-bottom:24px;margin-bottom:24px}
.okl-trace .okl-eyebrow {font-size:11px;letter-spacing:.18em;font-weight:750;color:#08796f}
.okl-trace h2 {font-size:clamp(28px,4vw,44px);letter-spacing:-.04em;line-height:1.15;margin:12px 0}
.okl-trace h3 {font-size:20px;letter-spacing:-.02em}
.okl-trace .okl-badge {display:inline-block;border:1px solid #acd6cd;background:#e5f3ef;border-radius:24px;padding:4px 12px;font-size:12px;font-weight:650}
.okl-trace .okl-stats {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}
.okl-trace .okl-stats>div {background:white;border:1px solid var(--okl-line);border-radius:12px;padding:18px}
.okl-trace .okl-stats span {display:block;color:var(--okl-muted);font-size:12px}
.okl-trace .okl-stats strong {display:block;font-size:28px;letter-spacing:-.03em}
.okl-trace .okl-note {background:#edf4fa;border-left:3px solid #527f9e;border-radius:6px;padding:16px;margin:24px 0}
.okl-trace .okl-overview {background:white;border:1px solid var(--okl-line);border-radius:14px;padding:20px;margin:24px 0}
.okl-trace .okl-movement {display:grid;grid-template-columns:minmax(100px,1fr) 2fr minmax(64px,1fr);gap:16px;align-items:center;text-decoration:none;color:inherit;padding:12px 0;border-top:1px solid #edf1f4}
.okl-trace .okl-group-label {overflow-wrap:anywhere;font-weight:600}
.okl-trace .okl-track {height:10px;background:#eff3f6;border-radius:8px;overflow:hidden}
.okl-trace .okl-track>span {height:100%;display:block;border-radius:8px}
.okl-trace .increase {background:#168875}.okl-trace .decrease {background:#b6593d}
.okl-trace .okl-delta {text-align:right;font-variant-numeric:tabular-nums;font-weight:650;overflow-wrap:anywhere}
.okl-trace details {border:1px solid var(--okl-line);border-radius:10px;padding:14px;margin:12px 0;background:#fff}
.okl-trace details details {background:#f8fafb}
.okl-trace summary {cursor:pointer;font-weight:600;overflow-wrap:anywhere}
.okl-trace table {border-collapse:collapse;margin:16px 0;width:100%;background:#fff;font-variant-numeric:tabular-nums}
.okl-trace caption {text-align:left;font-weight:650;padding:8px 0}
.okl-trace th,.okl-trace td {text-align:left;padding:10px 16px;border-bottom:1px solid var(--okl-line)}
.okl-trace .okl-scroll {overflow:auto}
.okl-trace .okl-toolbar {display:flex;flex-wrap:wrap;gap:10px;align-items:flex-end;margin-top:24px}
.okl-trace .okl-toolbar label {font-size:12px;font-weight:600;flex:1;min-width:160px}
.okl-trace input,.okl-trace select,.okl-trace button {font:inherit;padding:10px 12px;border:1px solid #b8c9d3;background:white;border-radius:8px;max-width:100%;color:inherit}
.okl-trace input,.okl-trace select {display:block;width:100%;margin-top:6px}
.okl-trace button {cursor:pointer;font-size:13px;font-weight:600;min-height:44px}
.okl-trace :focus-visible {outline:3px solid #168875;outline-offset:3px}
.okl-trace [hidden] {display:none !important}
@media(max-width:560px){.okl-trace .okl-stats{grid-template-columns:1fr}.okl-trace .okl-movement{grid-template-columns:1fr 1fr 70px;gap:8px}.okl-trace .okl-stats strong{font-size:24px}}
@media print{.okl-trace .okl-toolbar{display:none}.okl-trace{padding:0;background:white}.okl-trace details{break-inside:avoid}}
</style>"""

_SCRIPT = """<script>(function () {
const root = document.getElementById('__VIEW_ID__');
const groups = Array.from(root.querySelectorAll('[data-group]'));
const search = root.querySelector('[data-search]');
const reason = root.querySelector('[data-reason]');
const overview = root.querySelector('[data-overview]');
if (overview) overview.addEventListener('click', event => {
  const link = event.target.closest('[data-jump]');
  if (!link) return;
  const target = document.getElementById(link.hash.slice(1));
  if (!target) return;
  event.preventDefault();
  search.value = ''; reason.value = ''; filter();
  target.open = true;
  target.scrollIntoView({block: 'start'});
  target.querySelector('summary').focus();
});
function filter() {
  const query = search.value.toLocaleLowerCase();
  let visible = 0;
  groups.forEach(group => {
    const headingMatches = group.querySelector('summary').textContent.toLocaleLowerCase().includes(query);
    let matches = 0;
    group.querySelectorAll('[data-transition]').forEach(transition => {
      const textMatches = headingMatches || transition.textContent.toLocaleLowerCase().includes(query);
      transition.hidden = !(textMatches && (!reason.value || transition.dataset.transition === reason.value));
      if (!transition.hidden) { matches++; if (query || reason.value) transition.open = true; }
    });
    group.hidden = matches === 0 && (reason.value !== '' || !headingMatches);
    if (!group.hidden) { visible++; if (query || reason.value) group.open = true; }
  });
  root.querySelector('[data-results]').textContent = visible + ' of ' + groups.length + ' groups shown';
}
search.addEventListener('input', filter);
reason.addEventListener('change', filter);
root.querySelector('[data-expand]').addEventListener('click', () => {
  root.querySelectorAll('details').forEach(item => { if (!item.hidden) item.open = true; });
});
root.querySelector('[data-collapse]').addEventListener('click', () => {
  root.querySelectorAll('details').forEach(item => { item.open = false; });
});
filter();
})();</script>"""
