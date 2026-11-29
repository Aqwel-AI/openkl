"""Notebook and standalone HTML views of an OpenKL trace comparison."""

from collections import defaultdict
from html import escape
from pathlib import Path

from ._utils import positive_int
from .reports import WorkflowReport


def _format(value):
    if value is None:
        return "—"
    return escape(str(value))


class TraceComparison(WorkflowReport):
    """A trace comparison with expandable source evidence for each affected group."""

    def to_html(self, path=None, *, max_examples=25, show_keys=True, show_values=True):
        """Render a standalone audit view. Disable source keys/values before sharing."""
        page = ("<!doctype html><html lang='en'><meta charset='utf-8'>"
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
        for change in self["changed_rows"]:
            old, new = change["before"], change["after"]
            old_status, new_status = old[0] if old else "absent", new[0] if new else "absent"
            reason = f"{old_status} → {new_status}"
            groups = {record[2] for record in (old, new) if record and record[2] is not None}
            for group in groups or {None}:
                index = group, reason
                totals[index] += 1
                if len(by_group[group][reason]) < max_examples:
                    by_group[group][reason].append(change)

        parts = ["<section><h3>OpenKL trace comparison</h3>",
                 f"<p>{len(self['groups'])} changed totals · {len(self['changed_rows'])} changed source rows</p>"]
        changed = {entry["group"]: entry for entry in self["groups"]}
        for group in dict.fromkeys([*changed, *by_group]):
            item = changed.get(group)
            heading = "Changes outside a group" if group is None else _format(group)
            if item is not None:
                heading += f" · {_format(item['before'])} → {_format(item['after'])}"
            parts.append(f"<details><summary>{heading}</summary>")
            for reason, examples in by_group[group].items():
                parts.append(f"<details><summary>{escape(reason)} ({totals[group, reason]})</summary><ul>")
                for entry in examples:
                    key = _format(entry["row_key"]) if show_keys else "Source row"
                    values = ""
                    if show_values:
                        old, new = entry["before"], entry["after"]
                        values = f" · {_format(old[3] if old else None)} → {_format(new[3] if new else None)}"
                    parts.append(f"<li>{key}{values}</li>")
                parts.append("</ul>")
                remaining = totals[group, reason] - len(examples)
                if remaining:
                    parts.append(f"<p>{remaining} more rows</p>")
                parts.append("</details>")
            parts.append("</details>")
        parts.append("</section>")
        return "".join(parts)
