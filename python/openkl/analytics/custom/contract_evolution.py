"""Conservative validation-acceptance compatibility and positional impact previews."""
import math

import numpy as np

from .quality import _validate_contract_definition
from .contract_view import ContractEvolutionReport


_DEFAULTS = {'required': True, 'max_missing_rate': 1, 'dtype': None,
             'min': None, 'max': None, 'allowed': None}


def _normalize(contract, allow_extra):
    _validate_contract_definition(contract, allow_extra)
    result = {}
    for name, rules in contract.items():
        spec = {**_DEFAULTS, **rules}
        if spec['allowed'] is not None:
            values = set()
            for value in spec['allowed']:
                if isinstance(value, np.generic):
                    value = value.item()
                if value is None or isinstance(value, float) and math.isnan(value):
                    continue  # Validation always skips nulls, independently of allowed values.
                if type(value) not in (str, bool, int, float):
                    raise TypeError('Contract evolution allowed values must be scalar strings, booleans or numbers')
                values.add(value)
            spec['allowed'] = sorted(values, key=lambda value: (type(value).__name__, repr(value)))
        result[name] = spec
    return result


def _compare(before, after, before_allow_extra, after_allow_extra):
    old, new = _normalize(before, before_allow_extra), _normalize(after, after_allow_extra)
    changes = []

    def add(column, rule, left, right, breaking, reason):
        changes.append({'column': column, 'rule': rule, 'before': left, 'after': right,
                        'breaking': bool(breaking), 'reason': reason})

    if before_allow_extra != after_allow_extra:
        add(None, 'allow_extra', before_allow_extra, after_allow_extra, not after_allow_extra,
            'Extra columns are now rejected.' if not after_allow_extra else 'Extra columns are now accepted.')
    for name in dict.fromkeys([*old, *new]):
        if name not in old:
            spec = new[name]
            constrained = any(spec[rule] is not None for rule in ('dtype', 'min', 'max', 'allowed')) or spec['max_missing_rate'] < 1
            breaking = spec['required'] or before_allow_extra and constrained
            add(name, 'column_added', None, spec, bool(breaking),
                'A new required column or constraints on previously unconstrained data can reject existing inputs.'
                if breaking else 'The new optional column does not reject previously accepted inputs.')
            continue
        if name not in new:
            add(name, 'column_removed', old[name], None, not after_allow_extra,
                'The removed contract column is now rejected as extra.' if not after_allow_extra
                else 'The column is no longer constrained; this does not remove it from the dataset.')
            continue
        for rule in _DEFAULTS:
            left, right = old[name][rule], new[name][rule]
            if rule == 'allowed' and left is not None and right is not None:
                if set(left) == set(right):
                    continue
            elif left == right:
                continue
            if rule == 'required':
                breaking = right
            elif rule == 'max_missing_rate':
                breaking = right < left
            elif rule == 'dtype':
                breaking = right is not None  # Dtype validation is exact, not a casting policy.
            elif rule in ('min', 'max'):
                breaking = right is not None and (left is None or (right > left if rule == 'min' else right < left))
            else:
                breaking = right is not None and (left is None or not set(left) <= set(right))
            add(name, rule, left, right, breaking,
                'This rule may reject previously accepted inputs.' if breaking else 'This rule is relaxed.')
    return {'changes': changes, 'backward_compatible': not any(change['breaking'] for change in changes),
            'breaking_changes': sum(change['breaking'] for change in changes),
            'before_allow_extra': before_allow_extra, 'after_allow_extra': after_allow_extra,
            'compatibility_note': 'Compatibility concerns validation acceptance, not downstream schema expectations. '
                                  'Checks are conservative: interacting rules can make a flagged restriction redundant. '
                                  'Passing on the current dataset does not prove compatibility for future data.'}


def _impact(validation, rows):
    batch_failed = any(failure['row'] is None for failure in validation['failures'])
    rejected = set(range(rows)) if batch_failed else {failure['row'] for failure in validation['failures']}
    return {'passed': validation['passed'], 'batch_failed': batch_failed,
            'accepted_rows': rows - len(rejected), 'rejected_rows': len(rejected),
            'rejected_positions': sorted(rejected), 'failures': validation['failures']}


class ContractEvolutionFunctions:
    def compare_contracts(self, before, after, *, before_allow_extra=True, after_allow_extra=True):
        """Compare rule definitions without reading or modifying the frame.

        A breaking change may reject inputs accepted before. Exact dtype
        changes are restrictive even when the new dtype has a wider range.
        """
        return ContractEvolutionReport(_compare(before, after, before_allow_extra, after_allow_extra),
                                       name='contract_comparison')

    def preview_contract_change(self, before, after, *, before_allow_extra=True, after_allow_extra=True):
        """Validate both contracts against the same frame, returning positions only.

        Batch-level failures reject every row, as in split_contract. No frame
        cells are exported, and neither the frame nor the contracts are changed.
        """
        result = _compare(before, after, before_allow_extra, after_allow_extra)
        old = _impact(self.validate_contract(before, allow_extra=before_allow_extra), len(self._frame))
        new = _impact(self.validate_contract(after, allow_extra=after_allow_extra), len(self._frame))
        old_positions, new_positions = set(old['rejected_positions']), set(new['rejected_positions'])
        counts = []
        for validation in (old, new):
            grouped = {}
            for failure in validation['failures']:
                grouped.setdefault((failure['column'], failure['rule']), set()).add(failure['row'])
            counts.append({key: {'rows': len(self._frame) if None in positions else len(positions),
                                 'batch_failed': None in positions} for key, positions in grouped.items()})
        rule_impacts = []
        for column, rule in dict.fromkeys([*counts[0], *counts[1]]):
            key = column, rule
            rule_impacts.append({'column': column, 'rule': rule,
                                 'before': counts[0].get(key, {'rows': 0, 'batch_failed': False}),
                                 'after': counts[1].get(key, {'rows': 0, 'batch_failed': False})})
        result.update(rows=len(self._frame), before=old, after=new, rule_impacts=rule_impacts,
                      newly_rejected_positions=sorted(new_positions - old_positions),
                      newly_accepted_positions=sorted(old_positions - new_positions),
                      still_rejected_rows=len(old_positions & new_positions),
                      still_accepted_rows=len(self._frame) - len(old_positions | new_positions))
        return ContractEvolutionReport(result, name='contract_change_preview')
