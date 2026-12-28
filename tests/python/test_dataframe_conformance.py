"""Generated independent-reference checks for the qualified CPU DataFrame path.

Unlike non-null, single-operation checks, these combine nullable, duplicate,
empty, Unicode and exact-int64 inputs across eager and lazy operations.
"""
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from hypothesis import given, settings, strategies as st

import openkl as okl


CHECK = settings(max_examples=50, deadline=None, derandomize=True)
KEY = st.one_of(st.none(), st.sampled_from([-2**60, -1, 0, 1, 2**60, 2**60 + 1]))
TEXT = st.one_of(st.none(), st.sampled_from(['', 'a', 'é', '東京', '🚀', 'a\x00b', 'line\nfeed']))
VALUE = st.one_of(st.none(), st.integers(-1000, 1000))
ROWS = st.lists(st.tuples(KEY, TEXT, VALUE), max_size=35)


@pytest.fixture(autouse=True)
def cpu_execution():
    with okl.device('cpu'):
        yield


def table(rows):
    return pa.table({'key': pa.array([r[0] for r in rows], type=pa.int64()),
                     'text': pa.array([r[1] for r in rows], type=pa.string()),
                     'value': pa.array([r[2] for r in rows], type=pa.int64()),
                     'position': pa.array(range(len(rows)), type=pa.int64())})


def reference(arrow):
    return arrow.to_pandas(types_mapper=pd.ArrowDtype)


def tuples(frame, names):
    # Never convert nullable int64 keys through floating-point pandas buffers.
    if isinstance(frame, okl.DataFrame):
        columns = [frame[name].to_list() for name in names]
        nulls = [frame[name].is_null().to_list() for name in names]
        return [tuple(None if mask[i] else col[i] for col, mask in zip(columns, nulls))
                for i in range(len(frame))]
    return [tuple(None if pd.isna(v) else v for v in row)
            for row in frame[names].itertuples(index=False, name=None)]


@CHECK
@given(ROWS, st.booleans(), st.booleans())
def test_nullable_multikey_sort_is_stable_and_nan_last(rows, ascending_key, ascending_text):
    arrow = table(rows)
    actual = okl.DataFrame.from_arrow(arrow).sort_values(['key', 'text'], ascending=[ascending_key, ascending_text])
    expected = reference(arrow).sort_values(['key', 'text'], ascending=[ascending_key, ascending_text],
                                           kind='stable', na_position='last')
    assert tuples(actual, ['key', 'text', 'value', 'position']) == tuples(expected, ['key', 'text', 'value', 'position'])


@CHECK
@given(ROWS, ROWS, st.sampled_from(['inner', 'left', 'right', 'outer']))
def test_nullable_single_key_join_rows_match_pandas(rows_left, rows_right, how):
    left, right = table(rows_left), table(rows_right)
    actual = okl.DataFrame.from_arrow(left).merge(okl.DataFrame.from_arrow(right), on='key', how=how)
    expected = reference(left).merge(reference(right), on='key', how=how, sort=False)
    names = ['key', 'text_x', 'text_y', 'value_x', 'position_x', 'value_y', 'position_y']
    assert Counter(tuples(actual, names)) == Counter(tuples(expected, names))
    # The qualified inner/left path promises pandas row order, including duplicates.
    if how in ('inner', 'left'):
        assert tuples(actual, names) == tuples(expected, names)


@CHECK
@given(ROWS, st.sampled_from(['sum', 'count', 'min', 'max', 'mean']))
def test_nullable_composite_groupby_matches_pandas(rows, aggregation):
    arrow = table(rows)
    actual = okl.DataFrame.from_arrow(arrow).groupby(['key', 'text']).agg({'value': aggregation})
    expected = reference(arrow).groupby(['key', 'text'], dropna=False, sort=False, as_index=False).agg({'value': aggregation})
    got = {row[:2]: row[2] for row in tuples(actual, ['key', 'text', f'value_{aggregation}'])}
    want = {row[:2]: row[2] for row in tuples(expected, ['key', 'text', 'value'])}
    assert got.keys() == want.keys()
    for key in want:
        if want[key] is None:
            assert got[key] is None
        elif aggregation == 'mean':
            assert got[key] == pytest.approx(want[key], rel=1e-12, abs=1e-12)
        else:
            assert got[key] == want[key]


@CHECK
@given(ROWS, st.integers(-1000, 1000))
def test_filter_projection_pipeline_matches_pandas(rows, threshold):
    arrow = table(rows)
    source = okl.DataFrame.from_arrow(arrow)
    plan = source.lazy().filter(okl.col('value') >= threshold).select('key', 'value', 'position')
    actual = plan.collect(device='cpu')
    expected = reference(arrow)
    expected = expected[expected.value >= threshold]
    assert tuples(actual, ['key', 'value', 'position']) == tuples(expected, ['key', 'value', 'position'])


@pytest.mark.parametrize('operation', ['collect', 'explain', 'analyze', 'collect_batches'])
def test_inspecting_or_executing_a_branch_does_not_change_shared_plan(operation):
    source = okl.DataFrame({'a': np.array([1, 2], dtype=np.int64),
                            'b': np.array([10, 20], dtype=np.int64)})
    base = source.lazy()
    branch = base.select('a')
    logical = base.explain(optimized=False)
    if operation == 'collect_batches':
        list(branch.collect_batches(batch_size=1))
    elif operation == 'explain':
        branch.explain()
    else:
        getattr(branch, operation)(device='cpu')
    assert base.explain(optimized=False) == logical
    assert base.collect(device='cpu').columns == ['a', 'b']
    assert base.select('b').collect(device='cpu')['b'].to_list() == [10, 20]


@pytest.mark.parametrize('dtype', [np.int32, np.int64, np.float32, np.float64])
@pytest.mark.parametrize('size', [0, 1, 7])
def test_explicit_numeric_dtype_roundtrip_and_widened_integer_reduction(dtype, size):
    values = np.full(size, 2_000_000_000 if np.issubdtype(dtype, np.integer) else .25, dtype=dtype)
    series = okl.Series(values)
    np.testing.assert_array_equal(series.to_numpy(), values)
    assert series.to_numpy().dtype == values.dtype
    assert series.sum() == values.sum()


@pytest.mark.parametrize('ascending', [True, False])
def test_radix_sort_nullable_extremes_matches_pandas(ascending):
    # Cross the radix threshold. Null keys must not collide with an int64 extremum.
    values = [None, -(2**63), 2**63 - 1, 0, None, 1] * 600
    arrow = pa.table({'key': pa.array(values, type=pa.int64()),
                      'tie': np.arange(len(values), dtype=np.int64) % 7,
                      'position': np.arange(len(values), dtype=np.int64)})
    actual = okl.DataFrame.from_arrow(arrow).sort_values(['key', 'tie'], ascending=[ascending, not ascending])
    expected = reference(arrow).sort_values(['key', 'tie'], ascending=[ascending, not ascending],
                                           kind='stable', na_position='last')
    assert tuples(actual, ['key', 'tie', 'position']) == tuples(expected, ['key', 'tie', 'position'])


@pytest.mark.parametrize('operation', ['gt', 'ge', 'lt', 'le', 'eq', 'ne'])
@pytest.mark.parametrize('threshold', [-2**63 - 1, -2**60 - 1, -1.5, 1.5, 2**60 + 1, 2**63,
                                       float('inf'), float('-inf'), float('nan')])
def test_integer_scalar_comparisons_are_exact_and_nullable(operation, threshold):
    import operator
    values = [-2**63, -2**60 - 1, -1, 0, 1, 2**60, 2**60 + 1, 2**63 - 1, None]
    series = okl.Series.from_arrow(pa.array(values, type=pa.int64()))
    actual = getattr(operator, operation)(series, threshold)
    expected = [None if value is None else getattr(operator, operation)(value, threshold) for value in values]
    got = [None if missing else bool(value) for value, missing in zip(actual.to_list(), actual.is_null().to_list())]
    assert got == expected


@pytest.mark.parametrize('operation', ['and_', 'or_', 'xor'])
def test_nullable_boolean_masks_follow_three_valued_logic(operation):
    import operator
    pairs = [(left, right) for left in (True, False, None) for right in (True, False, None)]
    left, right = zip(*pairs)
    a, b = (okl.Series.from_arrow(pa.array(values, type=pa.bool_())) for values in (left, right))
    result = getattr(operator, operation)(a, b)
    expected = getattr(operator, operation)(pd.Series(left, dtype='boolean'), pd.Series(right, dtype='boolean'))
    got = [None if missing else bool(value) for value, missing in zip(result.to_list(), result.is_null().to_list())]
    assert got == [None if pd.isna(value) else bool(value) for value in expected]
    data = okl.DataFrame({'position': np.arange(len(pairs), dtype=np.int64)})
    assert data[result]['position'].to_list() == np.flatnonzero(expected.fillna(False).to_numpy(dtype=bool)).tolist()
    assert data[~a]['position'].to_list() == [3, 4, 5]


@pytest.mark.parametrize('aggregation', ['sum', 'min', 'max'])
def test_integer_group_aggregates_preserve_large_values_and_all_null_groups(aggregation):
    base = 2**60
    arrow = pa.table({'group': ['a', 'a', 'b', 'c', None],
                      'value': pa.array([base + 1, None, None, -base + 2, 9], type=pa.int64())})
    actual = okl.DataFrame.from_arrow(arrow).groupby('group').agg({'value': aggregation})
    expected = reference(arrow).groupby('group', dropna=False, sort=False, as_index=False).agg({'value': aggregation})
    assert tuples(actual, ['group', f'value_{aggregation}']) == tuples(expected, ['group', 'value'])
    assert actual[f'value_{aggregation}'].to_arrow().type == pa.int64()


def test_group_sum_checks_int64_overflow_and_allows_intermediate_cancellation():
    maximum = 2**63 - 1
    df = okl.DataFrame({'k': [1, 1], 'v': np.array([maximum, 1], dtype=np.int64)})
    with pytest.raises(OverflowError, match='int64'):
        df.groupby('k').agg({'v': 'sum'})
    df = okl.DataFrame({'k': [1, 1, 1], 'v': np.array([maximum, 1, -1], dtype=np.int64)})
    assert df.groupby('k').agg({'v': 'sum'})['v_sum'].to_list() == [maximum]


def test_signed_zero_and_nan_keys_have_consistent_group_equality():
    arrow = pa.table({'key': pa.array([0., -0., np.nan, np.nan, 1.], type=pa.float64()),
                      'v': [1, 2, 3, 4, 5]})
    actual = okl.DataFrame.from_arrow(arrow).groupby('key').agg({'v': 'sum'})
    expected = pd.DataFrame({'key': [0., -0., np.nan, np.nan, 1.], 'v': [1, 2, 3, 4, 5]})
    expected = expected.groupby('key', dropna=False, sort=False, as_index=False).v.sum()
    assert tuples(actual, ['key', 'v_sum']) == tuples(expected, ['key', 'v'])


def test_slicing_preserves_validity_and_decimal_metadata():
    from decimal import Decimal
    arrow = pa.table({'value': pa.array([2**60 + 1, None, 7, None, 9], type=pa.int64()),
                      'text': ['a', None, '', None, '🚀'],
                      'money': pa.array([Decimal('1.20'), None, Decimal('-3.40'), None, Decimal('0.10')],
                                        type=pa.decimal128(20, 2))})
    frame = okl.DataFrame.from_arrow(arrow)
    for start, stop in [(0, 5), (1, 4), (3, 5), (5, 5)]:
        actual = frame.iloc[start:stop].to_arrow()
        assert actual.to_pydict() == arrow.slice(start, stop - start).to_pydict()
        assert actual.schema.field('money').type == pa.decimal128(20, 2)


def test_join_key_sequences_are_normalized_or_explicitly_rejected():
    df = okl.DataFrame({'key': [1, 2], 'other': [3, 4]})
    assert len(df.merge(df, on=['key'])) == 2
    with pytest.raises(NotImplementedError, match='composite'):
        df.merge(df, on=['key', 'other'])


def test_series_slices_and_empty_frame_slices_preserve_nulls_and_dtypes():
    arrow = pa.table({'value': pa.array([2**60 + 1, None, 3, None], type=pa.int64()),
                      'text': ['a', None, '', '🚀']})
    frame = okl.DataFrame.from_arrow(arrow)
    for selection in [slice(1, 4), slice(0, 0), slice(None, None, -1)]:
        positions = list(range(len(frame)))[selection]
        for name in frame.columns:
            series = frame[name]
            expected = [arrow[name][index].as_py() for index in positions]
            assert series[selection].to_arrow().to_pylist() == expected
            assert series.iloc[selection].to_arrow().to_pylist() == expected
        assert frame.iloc[selection].to_arrow().to_pydict() == arrow.take(pa.array(positions, type=pa.int64())).to_pydict()
    assert frame['value'][1] is None and frame['text'].iloc[1] is None
    assert frame.iloc[1, 0] is None
    assert frame.head(3).to_arrow().to_pydict() == arrow.slice(0, 3).to_pydict()


@pytest.mark.parametrize('operation', ['gt', 'ge', 'lt', 'le', 'eq', 'ne'])
def test_native_projection_comparisons_preserve_large_ints_and_validity(operation):
    import operator
    from openkl import _openkl
    base = 2**60
    values = [base, base + 1, None, base + 2]
    frame = okl.DataFrame.from_arrow(pa.table({'v': pa.array(values, type=pa.int64())}))
    expression = getattr(operator, operation)(okl.col('v'), np.int64(base + 1)).alias('result')
    actual = okl.DataFrame(_openkl.table_select(frame._tbl, [expression.to_cpp_expr()]))
    expected = [None if value is None else getattr(operator, operation)(value, base + 1) for value in values]
    got = [None if null else bool(value) for value, null in
           zip(actual['result'].to_list(), actual['result'].is_null().to_list())]
    assert got == expected


def test_native_aliasing_does_not_rename_input_columns():
    from openkl import _openkl
    frame = okl.DataFrame({'v': np.array([1, 2], dtype=np.int64)})
    actual = okl.DataFrame(_openkl.table_select(frame._tbl, [okl.col('v').alias('renamed').to_cpp_expr()]))
    assert actual.columns == ['renamed'] and frame.columns == ['v']
    assert frame['v'].to_list() == [1, 2]
    extra = okl.DataFrame(_openkl.table_with_columns(frame._tbl, [okl.col('v').alias('copy').to_cpp_expr()]))
    assert extra.columns == ['v', 'copy'] and frame.columns == ['v']


@pytest.mark.parametrize('operation', ['add', 'sub', 'mul'])
def test_native_integer_expressions_keep_precision_and_nulls(operation):
    import operator
    base = 2**60
    values = [base + 1, None, -base + 1]
    frame = okl.DataFrame.from_arrow(pa.table({'v': pa.array(values, type=pa.int64())}))
    expression = getattr(operator, operation)(okl.col('v'), 2).alias('result')
    from openkl.analytics.expr import select
    actual = select(frame, expression)
    assert actual['result'].to_arrow().to_pylist() == [None if v is None else getattr(operator, operation)(v, 2) for v in values]
    assert frame.columns == ['v']


def test_native_expression_overflow_is_not_hidden_by_python_fallback():
    df = okl.DataFrame({'v': np.array([2**63 - 1], dtype=np.int64)})
    from openkl.analytics.expr import select
    with pytest.raises(OverflowError, match='int64'):
        select(df, (okl.col('v') + 1).alias('result'))
    empty = okl.DataFrame({'v': np.array([], dtype=np.int64)})
    assert select(empty, okl.col('v'), okl.lit(1).alias('constant')).shape == (0, 2)


@pytest.mark.parametrize('operation', ['gt', 'ge', 'lt', 'le', 'eq', 'ne'])
def test_mixed_float_integer_comparison_does_not_round_integer_operand(operation):
    import operator
    from openkl import _openkl
    base = 2**60
    values = [base - 1, base, base + 1, None]
    source = okl.DataFrame.from_arrow(pa.table({'v': pa.array(values, type=pa.int64())}))
    expression = getattr(operator, operation)(okl.col('v'), float(base)).alias('result')
    result = okl.DataFrame(_openkl.table_select(source._tbl, [expression.to_cpp_expr()]))['result']
    expected = [None if v is None else getattr(operator, operation)(v, float(base)) for v in values]
    actual = [None if missing else bool(value) for value, missing in zip(result.to_list(), result.is_null().to_list())]
    assert actual == expected


@pytest.mark.parametrize('operation', ['add', 'sub', 'mul', 'truediv', 'pow'])
def test_scalar_and_binary_arithmetic_preserve_explicit_nulls(operation):
    import operator
    values = pa.array([4., None, 8.], type=pa.float64())
    source = okl.Series.from_arrow(values)
    for other in (2., okl.Series(np.array([2., 2., 2.], dtype=np.float64))):
        result = getattr(operator, operation)(source, other)
        assert result.is_null().to_list() == [0, 1, 0]
        expected = [getattr(operator, operation)(4., 2.), None, getattr(operator, operation)(8., 2.)]
        assert result.to_arrow().to_pylist() == expected
