"""Independent references and edge cases for mean/rate source attribution."""
import math

import numpy as np
import pandas as pd
import pytest
import openkl as okl
from openkl.analytics.custom.audit_view import TraceComparison


def trace(raw, right, aggregation='mean', predicate=None):
    frame = okl.DataFrame(raw)
    return frame.custom.trace_grouped_metric(
        okl.DataFrame(right), row_key='id', right_key='customer', on='customer',
        by='region', value='value', aggregation=aggregation,
        predicate=predicate if predicate is not None else [True] * len(frame))


def compare(before, after):
    return before['data'].custom.compare_traces(before, after)


def test_mean_denominator_changes_include_unchanged_rows_and_reconcile():
    customers = {'customer': [1], 'region': ['east']}
    before = trace({'id': [1, 2], 'customer': [1, 1], 'value': [10., 30.]}, customers)
    after = trace({'id': [1, 2, 3], 'customer': [1, 1, 1], 'value': [10., 30., 80.]}, customers)
    report = compare(before, after)
    assert before['source_rows'][(1,)][3] == 10  # raw source values remain intact
    assert report['groups'][0]['before_count'] == 2
    assert report['groups'][0]['after_count'] == 3
    assert report['groups'][0]['delta'] == 20
    rows = {row['row_key']: row for row in report['changed_rows']}
    assert rows[(1,)]['denominator_only'] and rows[(2,)]['denominator_only']
    assert not rows[(3,)]['denominator_only']
    assert math.fsum(row['allocations'][0]['delta'] for row in rows.values()) == pytest.approx(20)
    html = report.to_html()
    assert 'denominator changed' in html and 'Non-null count: 2 → 3' in html
    assert 'raw value 10' in html and 'How attribution works' in html
    redacted = report.to_html(show_keys=False, show_values=False)
    assert 'raw value' not in redacted and 'contribution delta' not in redacted
    restored = TraceComparison.from_json(report.to_json())
    assert restored['changed_rows'] == report['changed_rows']
    assert 'Understand what changed.' in restored.to_html()


@pytest.mark.parametrize('aggregation', ['mean', 'rate'])
def test_randomized_snapshots_match_pandas_and_row_allocations(aggregation):
    rng = np.random.default_rng(913)
    customers = {'customer': list(range(8)), 'region': ['east'] * 4 + ['west'] * 4}
    traces = []
    for snapshot in range(2):
        n = 90 + snapshot * 10
        values = rng.integers(0, 2, n).astype(float) if aggregation == 'rate' else rng.normal(20, 5, n)
        values[::11] = np.nan
        raw = {'id': list(range(n)), 'customer': rng.integers(0, 10, n).tolist(), 'value': values}
        mask = rng.integers(0, 2, n).astype(bool)
        result = trace(raw, customers, aggregation, mask)
        expected = (pd.DataFrame(raw)[mask].merge(pd.DataFrame(customers), on='customer', validate='many_to_one')
                    .groupby('region').value.mean().sort_index())
        actual = result['data'].to_pandas().set_index('region')[f'value_{aggregation}'].sort_index()
        np.testing.assert_allclose(actual, expected, rtol=1e-14)
        traces.append(result)
    report = compare(*traces)
    for group in report['groups']:
        deltas = [a['delta'] for row in report['changed_rows'] for a in row['allocations']
                  if a['group'] == group['group']]
        assert math.fsum(deltas) == pytest.approx(group['delta'], abs=1e-12)


def test_missing_all_null_and_new_groups_have_undefined_deltas():
    customers = {'customer': [1, 2], 'region': ['east', 'west']}
    before = trace({'id': [1, 2], 'customer': [1, 1], 'value': [np.nan, np.nan]}, customers)
    after = trace({'id': [1, 3], 'customer': [1, 2], 'value': [10., 50.]}, customers)
    assert before['group_counts'] == {('east',): 0}
    report = compare(before, after)
    assert len(report['groups']) == 2
    assert all(group['delta'] is None for group in report['groups'])
    assert all(a['delta'] is None for row in report['changed_rows'] for a in row['allocations'])
    assert 'undefined' in report.to_html()
    assert compare(before, before)['groups'] == []


def test_rates_validate_only_matched_nonnull_values_and_aggregation_compatibility():
    customers = {'customer': [1], 'region': ['east']}
    raw = {'id': [1, 2, 3], 'customer': [1, 1, 9], 'value': [1., 4., 7.]}
    result = trace(raw, customers, 'rate', [True, False, True])
    assert result['data']['value_rate'].to_list() == [1.]
    with pytest.raises(ValueError, match='Rate values'):
        trace(raw, customers, 'rate')
    with pytest.raises(ValueError, match='aggregation'):
        trace(raw, customers, 'median')
    with pytest.raises(ValueError, match='aggregation'):
        compare(result, trace(raw, customers, 'mean'))


def test_mean_avoids_overflow_and_integer_sum_remains_exact():
    customers = {'customer': [1], 'region': ['east']}
    raw = {'id': [1, 2], 'customer': [1, 1], 'value': np.array([1e308, 1e308], dtype=np.float64)}
    assert trace(raw, customers)['data']['value_mean'].to_list() == [1e308]
    raw['value'] = np.array([2**60 + 1, 2], dtype=np.int64)
    assert trace(raw, customers, 'sum')['data']['value_sum'].to_list() == [2**60 + 3]


def test_group_movement_nulls_and_empty_snapshots():
    raw = {'id': [1, 2, 3], 'customer': [1, 2, 3], 'value': [10., np.nan, 30.]}
    old = trace(raw, {'customer': [1, 2, 3], 'region': ['a', 'a', 'b']})
    new = trace(raw, {'customer': [1, 2, 3], 'region': ['b', 'a', 'b']})
    report = compare(old, new)
    changes = {group['group']: group for group in report['groups']}
    assert changes[('a',)]['delta'] is None
    assert changes[('b',)]['delta'] == -10
    assert math.fsum(a['delta'] for row in report['changed_rows'] for a in row['allocations']
                     if a['group'] == ('b',)) == -10
    empty = trace(raw, {'customer': [1, 2, 3], 'region': ['a', 'a', 'b']}, predicate=[False] * 3)
    assert len(empty['data']) == 0 and empty['group_counts'] == {}
    assert compare(empty, empty)['changed_rows'] == []


def test_unchanged_average_still_exposes_changed_denominator():
    customers = {'customer': [1], 'region': ['east']}
    before = trace({'id': [1], 'customer': [1], 'value': [10.]}, customers)
    after = trace({'id': [1, 2], 'customer': [1, 1], 'value': [10., 10.]}, customers)
    report = compare(before, after)
    assert report['groups'] == []
    assert len(report['changed_rows']) == 2
    assert report['before_counts'] == {('east',): 1}
    html = report.to_html()
    assert 'Non-null count: 1 → 2' in html
    assert 'No aggregate movements' in html
