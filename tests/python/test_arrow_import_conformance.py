"""Regressions for Arrow buffer offsets, ownership and stream termination."""
from decimal import Decimal

import numpy as np
import pyarrow as pa
import pytest
import openkl as okl


@pytest.mark.parametrize('dtype,values', [
    (pa.int8(), [None, -128, 127, 1, None, 0]),
    (pa.int16(), [None, -32768, 32767, 1, None, 0]),
    (pa.int32(), [None, -2**31, 2**31 - 1, 1, None, 0]),
    (pa.int64(), [None, -2**60, 2**60 + 1, 1, None, 0]),
    (pa.uint8(), [None, 0, 255, 1, None, 0]),
    (pa.uint16(), [None, 0, 65535, 1, None, 0]),
    (pa.uint32(), [None, 0, 2**32 - 1, 1, None, 0]),
    (pa.uint64(), [None, 0, 2**63 - 1, 1, None, 0]),
    (pa.float32(), [None, -1.25, 3.5, 1., None, 0.]),
    (pa.float64(), [None, -1.25, 3.5, 1., None, 0.]),
    (pa.bool_(), [None, True, False, True, None, False]),
    (pa.string(), [None, '', 'é\x00🚀', 'line\nfeed', None, 'last']),
    (pa.large_string(), [None, '', 'é\x00🚀', 'line\nfeed', None, 'last']),
    pytest.param(pa.string_view() if hasattr(pa, 'string_view') else pa.string(),
                 [None, '', 'é\x00🚀', 'long' * 20, None, 'last'],
                 marks=pytest.mark.skipif(not hasattr(pa, 'string_view'), reason='Arrow string views unavailable')),
    (pa.decimal128(20, 2), [None, Decimal('-12.25'), Decimal('45.50'), Decimal('1.00'), None, Decimal('0.00')]),
])
@pytest.mark.parametrize('offset', [1, 3])
def test_sliced_arrow_arrays_preserve_values_and_validity(dtype, values, offset):
    array = pa.array(values * 3, type=dtype).slice(offset, 10)
    result = okl.Series.from_arrow(array).to_arrow()
    assert result.to_pylist() == array.to_pylist()


@pytest.mark.parametrize('dtype', [pa.int64(), pa.string(), pa.large_string(), pa.bool_()])
def test_empty_tables_and_empty_batches_keep_schema(dtype):
    schema = pa.schema([pa.field('value', dtype)])
    empty = pa.RecordBatch.from_arrays([pa.array([], type=dtype)], schema=schema)
    for source in [pa.Table.from_batches([], schema=schema), pa.RecordBatchReader.from_batches(schema, [empty])]:
        frame = okl.DataFrame.from_arrow(source)
        assert frame.columns == ['value'] and len(frame) == 0
        assert frame.to_arrow().schema.field('value').type == dtype or pa.types.is_large_string(dtype)


def test_empty_batch_is_not_end_of_stream_and_errors_do_not_return_partial_results():
    schema = pa.schema([('value', pa.int64())])
    empty = pa.RecordBatch.from_arrays([pa.array([], type=pa.int64())], schema=schema)
    data = pa.RecordBatch.from_arrays([pa.array([2**60 + 1, None, 7], type=pa.int64())], schema=schema)
    reader = pa.RecordBatchReader.from_batches(schema, [empty, data, empty, data])
    assert okl.DataFrame.from_arrow(reader).to_arrow()['value'].to_pylist() == [2**60 + 1, None, 7] * 2
    def broken():
        yield data
        raise RuntimeError('producer failed halfway')
    reader = pa.RecordBatchReader.from_batches(schema, broken())
    with pytest.raises(RuntimeError, match='producer failed halfway'):
        okl.DataFrame.from_arrow(reader)


def test_all_null_strings_and_dictionaries_keep_length_and_nulls():
    for dtype in [pa.string(), pa.large_string()] + ([pa.string_view()] if hasattr(pa, 'string_view') else []):
        array = pa.array([None] * 4, type=dtype)
        assert okl.Series.from_arrow(array).to_arrow().to_pylist() == [None] * 4
    dictionary = pa.array(['a', None, '🚀'])
    indices = pa.array([0, 2, None, 1, 0], type=pa.int8())
    array = pa.DictionaryArray.from_arrays(indices, dictionary).slice(1, 4)
    assert okl.Series.from_arrow(array).to_arrow().to_pylist() == array.to_pylist()
    empty = pa.Table.from_arrays([array.slice(0, 0)], names=['category'])
    assert okl.DataFrame.from_arrow(empty).to_arrow()['category'].to_pylist() == []


def test_out_of_range_unsigned_and_timestamp_values_raise_instead_of_wrapping():
    with pytest.raises(OverflowError, match='uint64'):
        okl.Series.from_arrow(pa.array([2**63], type=pa.uint64()))
    with pytest.raises(OverflowError, match='timestamp'):
        okl.Series.from_arrow(pa.array([2**62], type=pa.int64()).cast(pa.timestamp('s')))


@pytest.mark.parametrize('unit', ['s', 'ms', 'us', 'ns'])
def test_sliced_timestamp_units_match_arrow_nanosecond_cast(unit):
    array = pa.array([0, None, 12345, -20], type=pa.int64()).cast(pa.timestamp(unit)).slice(1)
    actual = okl.Series.from_arrow(array).to_arrow().cast(pa.int64()).to_pylist()
    assert actual == array.cast(pa.timestamp('ns')).cast(pa.int64()).to_pylist()


def test_unsupported_layout_is_rejected_and_consumed_stream_cannot_be_reused():
    with pytest.raises(ValueError, match='Unsupported Arrow format'):
        okl.Series.from_arrow(pa.array([[1], [2]], type=pa.list_(pa.int64())))
    from openkl.core.c_data import from_c_stream
    capsule = pa.table({'value': [1]}).__arrow_c_stream__()
    assert len(from_c_stream(capsule)) == 1
    with pytest.raises(ValueError, match='consumed'):
        from_c_stream(capsule)
