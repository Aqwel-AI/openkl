"""Memory diagnostics report measured payloads without claiming an RSS limit."""
import numpy as np
import pytest
import openkl as okl


def test_numeric_payloads_threshold_and_results_do_not_change():
    frame = okl.DataFrame({'v': np.arange(6, dtype=np.int64)})
    plan = frame.lazy().filter(okl.col('v') > 2)
    report = plan.analyze(device='cpu', optimized=False, memory_warning_bytes=24)
    assert report['data']['v'].to_list() == [3, 4, 5]
    ops = report['operations']
    assert [op['known_output_bytes'] for op in ops] == [48, 24]
    assert ops[0]['output_column_bytes'] == {'v': 48}
    diag = report['memory_diagnostics']
    assert [item['node_id'] for item in diag['ranked_outputs']] == [0, 1]
    assert [item['node_id'] for item in diag['warnings']] == [0]
    assert not diag['unknown_output_nodes']
    assert all(op['peak_memory_bytes'] is None for op in ops)
    assert 'Memory diagnostics' in report.to_html()
    assert 'Output column payloads' in report.to_html()
    assert 'Post-execution' in report.to_html()
    assert 'memory_diagnostics' in report.to_json()


def test_mixed_columns_preserve_partial_numeric_measurements_and_escape_names():
    frame = okl.DataFrame({'text<unsafe>': ['a', 'b'], 'v': np.array([1, 2], dtype=np.int64)})
    report = frame.lazy().analyze(device='cpu', memory_warning_bytes=8)
    op = report['operations'][0]
    assert op['output_buffer_bytes'] is None
    assert op['known_output_bytes'] == 16
    assert op['output_column_bytes'] == {'text<unsafe>': None, 'v': 16}
    assert op['unknown_buffer_columns'] == ['text<unsafe>']
    diag = report['memory_diagnostics']
    assert diag['unknown_output_nodes'] == [0]
    assert diag['ranked_outputs'][0]['complete'] is False
    assert len(diag['warnings']) == 1
    html = report.to_html()
    assert 'partial' in html and 'text&lt;unsafe&gt;' in html and '<unsafe>' not in html


def test_spill_recommendation_and_no_threshold_default():
    query = okl.DataFrame({'k': [1, 1, 2], 'v': [1, 2, 3]}).lazy().groupby('k').agg({'v': 'sum'})
    report = query.analyze(device='cpu', memory_warning_bytes=1)
    assert any('spill=True' in advice for advice in report['memory_diagnostics']['recommendations'])
    default = query.analyze(device='cpu')['memory_diagnostics']
    assert default['warning_bytes'] is None and default['warnings'] == []
    empty = okl.DataFrame({'v': np.array([], dtype=np.int64)}).lazy().analyze(device='cpu')
    assert empty['operations'][0]['known_output_bytes'] == 0


@pytest.mark.parametrize('value', [0, -1, True, 1.5, '10'])
def test_invalid_threshold_rejected_before_execution(monkeypatch, value):
    from openkl.analytics.lazy import DataFrameScan
    def fail(*args, **kwargs):
        pytest.fail('Invalid diagnostic thresholds must be rejected before execution')
    monkeypatch.setattr(DataFrameScan, 'execute', fail)
    plan = okl.DataFrame({'v': [1]}).lazy()
    with pytest.raises((TypeError, ValueError)):
        plan.analyze(memory_warning_bytes=value)
