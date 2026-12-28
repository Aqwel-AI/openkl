"""Source attribution and safe offline rendering for the trace explorer."""
import re

import pytest

from openkl.analytics.custom.audit_view import TraceComparison


def comparison(rows, groups=()):
    return TraceComparison({"groups": list(groups), "changed_rows": rows,
                            "before_stages": {"matched": 3, "filtered": 1},
                            "after_stages": {"matched": 2, "unmatched": 1}},
                           name="trace_comparison")


def test_moved_rows_attribute_removal_and_addition_to_respective_groups(tmp_path):
    report = comparison([
        {"row_key": ("order-secret",),
         "before": ("matched", ("customer-secret",), ("east",), 70),
         "after": ("matched", ("customer-secret",), ("west",), 90)},
    ], [{"group": ("east",), "before": 70, "after": None, "delta": -70},
        {"group": ("west",), "before": None, "after": 90, "delta": 90}])
    path = tmp_path / "changes.html"
    html = report.to_html(path)
    assert path.read_text() == html
    assert "contribution delta -70" in html
    assert "contribution delta 90" in html
    assert "contribution 70 → 0 · delta -70" in html
    assert "contribution 0 → 90 · delta 90" in html
    assert "joined source" in html
    assert "data-search" in html and "data-reason" in html
    assert "https://" not in html and 'src=' not in html
    redacted = report.to_html(show_keys=False, show_values=False)
    assert "order-secret" not in redacted and "customer-secret" not in redacted
    assert "contribution" not in redacted


def test_full_transition_delta_survives_example_limit_and_zero_limit():
    rows = [{"row_key": (i,), "before": ("matched", (i,), ("east",), amount),
             "after": ("filtered", None, None, None)}
            for i, amount in enumerate([10, 20, 30])]
    report = comparison(rows)
    html = report.to_html(max_examples=1)
    assert "contribution delta -60" in html
    assert "2 more rows" in html
    assert "contribution 20 →" not in html
    html = report.to_html(max_examples=0)
    assert "contribution delta -60" in html and "3 more rows" in html


def test_absent_null_and_outside_group_evidence():
    report = comparison([
        {"row_key": (1,), "before": None, "after": ("matched", (1,), ("new",), None)},
        {"row_key": (2,), "before": ("filtered", None, None, None),
         "after": ("unmatched", None, None, None)},
    ])
    html = report.to_html()
    assert "absent → matched" in html and "contribution delta 0" in html
    assert "Changes outside a group" in html
    assert "Before: absent" in html and "After: unmatched" in html


def test_escaping_empty_state_and_independent_notebook_instances():
    payload = "</script><img src=x onerror=alert(1)>"
    report = comparison([{"row_key": (payload,), "before": None,
                          "after": ("matched", (payload,), (payload,), 1)}])
    html = report.to_html()
    assert payload not in html and "&lt;/script&gt;" in html
    first, second = report._repr_html_(), report._repr_html_()
    pattern = r"id='(okl-trace-[a-f0-9]+)'"
    assert re.search(pattern, first)[1] != re.search(pattern, second)[1]
    assert "No changes between these snapshots" in comparison([]).to_html()
    with pytest.raises(TypeError):
        report.to_html(show_keys="false")
    with pytest.raises(ValueError):
        report.to_html(max_examples=-1)


def test_search_transition_and_expansion_handlers():
    """Execute the shipped script against a small DOM fixture, without a browser."""
    import shutil
    import subprocess
    from openkl.analytics.custom.audit_view import _SCRIPT

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required to exercise JavaScript event handlers")
    fixture = r"""
const assert = require('node:assert/strict');
function control() { return {value: '', addEventListener(event, fn) { this[event] = fn; }}; }
function group(name, reason, evidence) {
  const transition = {textContent: evidence, dataset: {transition: reason}, hidden: false, open: false};
  return {hidden: false, open: false, transition,
    querySelector() { return {textContent: name, focus() { global.focused = name; }}; },
    scrollIntoView() { global.scrolled = name; },
    querySelectorAll() { return [transition]; }};
}
const east = group('east', 'matched → filtered', 'order-123');
const west = group('west', 'absent → matched', 'order-456');
const groups = [east, west];
const controls = Object.fromEntries(['search', 'reason', 'expand', 'collapse', 'results', 'overview'].map(k => ['[data-'+k+']', control()]));
const root = {
  querySelector(key) { return controls[key]; },
  querySelectorAll(key) { return key === '[data-group]' ? groups : groups.flatMap(g => [g, g.transition]); }
};
global.document = {getElementById(id) { return id === 'west' ? west : root; }};
"""
    checks = r"""
assert.equal(controls['[data-results]'].textContent, '2 of 2 groups shown');
controls['[data-search]'].value = 'ORDER-123';
controls['[data-search]'].input();
assert.equal(east.hidden, false); assert.equal(west.hidden, true); assert.equal(east.open, true);
controls['[data-reason]'].value = 'absent → matched';
controls['[data-reason]'].change();
assert.equal(east.hidden, true); assert.equal(west.hidden, true);
controls['[data-search]'].value = '';
controls['[data-search]'].input();
assert.equal(west.hidden, false);
controls['[data-collapse]'].click();
assert.equal(west.open, false); assert.equal(west.transition.open, false);
controls['[data-expand]'].click();
assert.equal(west.open, true); assert.equal(west.transition.open, true);
controls['[data-reason]'].value = '';
controls['[data-reason]'].change();
assert.equal(east.hidden, false); assert.equal(west.hidden, false);
controls['[data-search]'].value = 'order-123';
controls['[data-search]'].input();
let prevented = false;
controls['[data-overview]'].click({target: {closest() { return {hash: '#west'}; }}, preventDefault() { prevented = true; }});
assert.equal(prevented, true); assert.equal(west.hidden, false); assert.equal(west.open, true);
assert.equal(global.focused, 'west'); assert.equal(global.scrolled, 'west');
"""
    script = _SCRIPT.removeprefix('<script>').removesuffix('</script>')
    subprocess.run([node, '-e', fixture + script + checks], check=True, capture_output=True, text=True)
