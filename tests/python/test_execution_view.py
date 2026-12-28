"""Visual execution metadata must preserve measured dependencies and unknowns."""
import re

import openkl as okl
from openkl.analytics.custom.execution_view import ExecutionReport
from openkl.analytics.custom.reports import WorkflowReport


def test_query_dependency_links_and_metadata_export(tmp_path):
    left = okl.DataFrame({'k': [1, 2, 3], 'v': [10, 20, 30]})
    right = okl.DataFrame({'k': [1, 3], 'w': [40, 50]})
    report = left.lazy().join(right, on='k').filter(okl.col('v') > 15).analyze(device='cpu', optimized=False)
    ops = report['operations']
    assert [op['input_nodes'] for op in ops] == [[], [], [0, 1], [2]]
    assert [op['output_rows'] for op in ops] == [3, 2, 2, 1]
    path = tmp_path / 'query.html'
    html = report.to_html(path)
    assert path.read_text() == html
    assert 'Measured operators' in html and 'Peak memory bytes' in html
    assert 'unknown' in html
    ids = set(re.findall(r'id="([^"]+)"', html))
    links = set(re.findall(r'href="#([^"]+)"', html))
    assert links <= ids and len(links) == 3
    assert not ids.intersection(re.findall(r'id="([^"]+)"', report._repr_html_()))
    assert '$frame' not in html  # The visualization contains measurements, not frame cells.
    restored = ExecutionReport.from_json(report.to_json())
    assert restored['operations'] == ops
    assert 'Measured operators' in restored.to_html()
    selected = report.to_html(fields=['wall_ns'])
    assert 'Measured operators' not in selected and 'wall_ns' in selected


def test_profile_events_outside_stages_and_workflow_view():
    with okl.profile() as session:
        okl.profiler.record_profile_event('outside', [3], duration_ns=11)
        with session.stage('load <unsafe>'):
            okl.profiler.record_profile_event('inside', [2], duration_ns=7)
    report = session.execution_report()
    html = report.to_html()
    assert 'All native events' in html and 'outside' in html and 'inside' in html
    assert 'load &lt;unsafe&gt;' in html and '<unsafe>' not in html
    assert 'Transfer time' in html and 'unknown' in html
    assert 'Named stages' in session.workflow_report().to_html()
    assert isinstance(report, WorkflowReport)


def test_unknown_zero_and_incomplete_telemetry_escape_content():
    report = ExecutionReport({'wall_ns': 0, 'dropped_events': 2, 'operations': [
        {'op_name': '<script>bad()</script>', 'device': 'CPU', 'duration_ns': 0,
         'transfer_duration_ns': None, 'device_duration_ns': None,
         'bytes_transferred': 0, 'fallback_reason': '<kernel unavailable>'}]})
    html = report.to_html()
    assert '<script>' not in html and '&lt;script&gt;' in html
    assert '&lt;kernel unavailable&gt;' in html and 'Telemetry is incomplete' in html
    assert '0.000 ms' in html and 'unknown' in html
    assert 'No stages or operations recorded' in ExecutionReport({'wall_ns': None}).to_html()
