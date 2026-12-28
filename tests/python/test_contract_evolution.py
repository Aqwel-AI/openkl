"""Compatibility classification and non-mutating, batch-aware contract previews."""
import copy

import numpy as np
import pytest
import openkl as okl
from openkl.analytics.custom.contract_view import ContractEvolutionReport


def frame():
    return okl.DataFrame({'amount': np.array([-5, 10, 25, 70], dtype=np.int64),
                          'status': ['new', 'paid', 'paid', 'void']})


@pytest.mark.parametrize('before,after,breaking', [
    ({'min': 0}, {'min': 10}, True), ({'min': 10}, {'min': 0}, False),
    ({'max': 100}, {'max': 50}, True), ({'max': 50}, {'max': 100}, False),
    ({}, {'min': 0}, True), ({'max': 50}, {}, False),
    ({'required': False}, {}, True), ({}, {'required': False}, False),
    ({'max_missing_rate': .5}, {'max_missing_rate': .1}, True),
    ({'max_missing_rate': .1}, {}, False),
    ({'dtype': 'int32'}, {'dtype': 'int64'}, True), ({'dtype': 'int64'}, {}, False),
    ({'allowed': [1, 2]}, {'allowed': [1, 2, 3]}, False),
    ({'allowed': [1, 2]}, {'allowed': [2, 3]}, True),
    ({}, {'allowed': [1]}, True), ({'allowed': [1]}, {}, False),
])
def test_rule_classification(before, after, breaking):
    report = frame().custom.compare_contracts({'amount': before}, {'amount': after})
    assert report['backward_compatible'] is not breaking
    assert report['changes'][0]['breaking'] is breaking


def test_semantic_defaults_allowed_order_and_null_members_are_equivalent(monkeypatch):
    accessor = frame().custom
    def fail(*args, **kwargs):
        pytest.fail('Definition comparison must not validate or inspect frame values')
    monkeypatch.setattr(accessor, 'validate_contract', fail)
    report = accessor.compare_contracts(
        {'amount': {'allowed': [None, 1, 2, 2, float('nan')]}},
        {'amount': {'required': True, 'max_missing_rate': 1, 'allowed': [2, 1]}})
    assert report['changes'] == [] and report['backward_compatible']


def test_column_changes_and_extra_column_policy():
    accessor = frame().custom
    assert not accessor.compare_contracts({}, {'new': {}})['backward_compatible']
    assert accessor.compare_contracts({}, {'new': {'required': False}})['backward_compatible']
    assert not accessor.compare_contracts({}, {'new': {'required': False, 'min': 0}})['backward_compatible']
    assert accessor.compare_contracts({}, {'new': {'required': False, 'min': 0}}, before_allow_extra=False)['backward_compatible']
    assert accessor.compare_contracts({'old': {}}, {})['backward_compatible']
    assert not accessor.compare_contracts({'old': {}}, {}, after_allow_extra=False)['backward_compatible']
    report = accessor.compare_contracts({}, {}, before_allow_extra=True, after_allow_extra=False)
    assert report['changes'][0]['rule'] == 'allow_extra' and report['breaking_changes'] == 1


def test_preview_deduplicates_failures_tracks_recoveries_and_does_not_mutate():
    data = frame()
    before = {'amount': {'min': 0}, 'status': {'allowed': ['new', 'paid']}}
    after = {'amount': {'min': -10, 'max': 50}, 'status': {'allowed': ['new', 'paid']}}
    original = copy.deepcopy((before, after))
    values = data.to_dict()
    report = data.custom.preview_contract_change(before, after)
    assert report['before']['rejected_positions'] == [0, 3]
    assert report['after']['rejected_positions'] == [3]  # row 3 violates two rules
    assert report['newly_rejected_positions'] == []
    assert report['newly_accepted_positions'] == [0]
    assert report['still_rejected_rows'] == 1 and report['still_accepted_rows'] == 2
    impacts = {(item['column'], item['rule']): item for item in report['rule_impacts']}
    assert impacts['amount', 'max']['after']['rows'] == 1
    assert impacts['status', 'allowed']['before']['rows'] == 1
    assert impacts['status', 'allowed']['after']['rows'] == 1
    assert report['after']['rejected_positions'] == data.custom.split_contract(after)['rejected_positions'].tolist()
    assert (before, after) == original
    for name, column in values.items():
        np.testing.assert_array_equal(data.to_dict()[name], column)
    assert not report['backward_compatible']  # tightening a bound can break future data


def test_batch_failures_reject_every_row_and_empty_batch_still_fails():
    data = frame()
    report = data.custom.preview_contract_change({}, {'absent': {}})
    assert report['newly_rejected_positions'] == [0, 1, 2, 3]
    assert report['after']['batch_failed']
    dtype = data.custom.preview_contract_change({}, {'amount': {'dtype': 'string'}})
    assert dtype['after']['rejected_rows'] == 4
    recovery = data.custom.preview_contract_change({'absent': {}}, {})
    assert recovery['newly_accepted_positions'] == [0, 1, 2, 3]
    empty = okl.DataFrame({'amount': np.array([], dtype=np.int64)})
    preview = empty.custom.preview_contract_change({}, {'absent': {}})
    assert preview['after']['batch_failed'] and not preview['after']['passed']
    assert preview['newly_rejected_positions'] == []
    assert preview['rule_impacts'][0]['after'] == {'rows': 0, 'batch_failed': True}


def test_missing_rate_failure_and_large_integer_boundary_precision():
    data = okl.DataFrame({'amount': np.array([1., np.nan, 3.], dtype=np.float64)})
    result = data.custom.preview_contract_change({}, {'amount': {'max_missing_rate': 0}})
    assert result['newly_rejected_positions'] == [0, 1, 2]
    base = 2**60
    data = okl.DataFrame({'amount': np.array([base, base + 1, base + 2], dtype=np.int64)})
    result = data.custom.preview_contract_change({'amount': {'min': base}}, {'amount': {'min': base + 1}})
    assert result['newly_rejected_positions'] == [0]


def test_invalid_definitions_match_validator_errors():
    accessor = frame().custom
    for contract, error in [({'amount': {'unknown': 1}}, ValueError),
                            ({'amount': {'required': 'yes'}}, TypeError),
                            ({'amount': {'min': 10, 'max': 1}}, ValueError),
                            ({'amount': {'max_missing_rate': 2}}, ValueError),
                            ({'amount': {'allowed': 'paid'}}, TypeError)]:
        with pytest.raises(error):
            accessor.compare_contracts({}, contract)
        with pytest.raises(error):
            accessor.validate_contract(contract)
    with pytest.raises(TypeError):
        accessor.compare_contracts({}, {}, after_allow_extra='no')
    with pytest.raises(TypeError, match='scalar'):
        accessor.compare_contracts({}, {'amount': {'allowed': [[1]]}})


def test_html_escape_example_limits_and_roundtrip(tmp_path):
    data = frame()
    report = data.custom.preview_contract_change({}, {'<unsafe>': {}, 'amount': {'min': 20}})
    html = report.to_html(tmp_path / 'preview.html', max_examples=1)
    assert 'Review the rules.' in html and 'Potentially breaking' in html
    assert '<unsafe>' not in html and '&lt;unsafe&gt;' in html
    assert 'Entire batch' in html and '3 more positions in JSON' in html
    assert '<script' not in html and 'https://' not in html
    assert 'void' not in html and 'paid' not in html  # source cells are not exported
    restored = ContractEvolutionReport.from_json(report.to_json())
    assert restored['after'] == report['after']
    assert 'Impact on this dataset' in restored.to_html()
    assert 'Impact on this dataset' not in report.to_html(fields=['rows'])
    assert '4 more positions in JSON' in report.to_html(max_examples=0)
    with pytest.raises(ValueError):
        report.to_html(max_examples=-1)
