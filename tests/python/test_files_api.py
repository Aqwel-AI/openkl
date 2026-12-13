from pathlib import Path

import pytest

pa = pytest.importorskip('pyarrow')
import pyarrow.csv as csv
import pyarrow.parquet as pq
from openkl import files


@pytest.fixture
def data(tmp_path):
    table = pa.table({'id': [1, 1, 2], 'value': ['a', None, 'c']})
    path = tmp_path / 'data.parquet'
    pq.write_table(table, path)
    return path


def test_inspect_scan_and_quality(data):
    import pyarrow.dataset as ds
    assert files.detect_format(data) == 'parquet'
    assert files.inspect(data)['schema'].names == ['id', 'value']
    assert files.preview(data, rows=1).num_rows == 1
    batches = list(files.search_rows(data, expression=ds.field('id') == 2))
    assert sum(batch.num_rows for batch in batches) == 1
    quality = files.check_quality(data, keys=['id'])
    assert quality['rows'] == 3
    assert quality['null_counts']['value'] == 1
    assert quality['duplicate_groups'].to_pylist() == [{'id': 1, 'count': 2}]


def test_checkpoint_and_compatibility(data, tmp_path):
    saved = files.checkpoint([data])
    other = tmp_path / 'other.parquet'
    pq.write_table(pa.table({'id': [1]}), other)
    assert not files.check_compatibility([data, other])['compatible']
    assert files.changed_files(saved, [data, other])['added'] == [str(other)]
    data.write_bytes(b'changed')
    assert files.changed_files(saved)['modified'] == [str(data)]
    assert files.find_corrupt([data])


def test_csv_and_file_listing(tmp_path):
    path = tmp_path / 'data.csv'
    csv.write_csv(pa.table({'x': [1, 2]}), path)
    assert files.detect_format(path) == 'csv'
    assert files.read(path).num_rows == 2
    assert files.list_files(tmp_path, pattern='*.csv') == [path]
    assert files.summarize_folder(tmp_path)['.csv']['count'] == 1
    with pytest.raises(ValueError):
        list(files.read_batches(path, batch_size=0))


def test_native_fingerprint_and_format_errors(tmp_path):
    import hashlib
    path = tmp_path / 'դատա.CSV'
    content = b'abc' * 4097
    path.write_bytes(content)
    assert files.detect_format(path) == 'csv'
    assert files.fingerprint(path, chunk_size=7) == hashlib.sha256(content).hexdigest()
    assert files.fingerprint(path, chunk_size=65536) == hashlib.sha256(content).hexdigest()
    with pytest.raises(ValueError):
        files.fingerprint(path, chunk_size=0)
    with pytest.raises(FileNotFoundError):
        files.detect_format(tmp_path / 'missing.csv')
    unknown = tmp_path / 'unknown'
    unknown.write_bytes(b'not a known format')
    with pytest.raises(ValueError):
        files.detect_format(unknown)


def test_convert_streams_and_never_overwrites(data, tmp_path):
    out = tmp_path / 'converted.csv'
    assert files.convert(data, out, batch_size=1) == {'path': str(out), 'rows': 3}
    assert files.read(out).num_rows == 3
    before = out.read_bytes()
    with pytest.raises(FileExistsError):
        files.convert(data, out)
    assert out.read_bytes() == before
    assert not list(tmp_path.glob('.openkl-*'))
    parquet = tmp_path / 'again.parquet'
    assert files.convert(out, parquet)['rows'] == 3
    assert pq.read_table(parquet).num_rows == 3
    with pytest.raises(ValueError):
        files.convert(data, tmp_path / 'bad.txt')


def test_read_many_and_schema_diff(data, tmp_path):
    same = tmp_path / 'same.parquet'
    pq.write_table(pq.read_table(data), same)
    assert files.read_many([data, same], columns=['id']).to_pydict() == {'id': [1, 1, 2, 1, 1, 2]}
    different = tmp_path / 'different.parquet'
    pq.write_table(pa.table({'id': ['one'], 'extra': [3]}), different)
    info = files.compare_schema([data, different])[1]
    assert info['added_columns'] == ['extra']
    assert info['missing_columns'] == ['value']
    assert info['type_changes'] == [{'column': 'id', 'expected': 'int64', 'actual': 'string'}]
    with pytest.raises(ValueError, match='schemas'):
        files.read_many([data, different])
    with pytest.raises(ValueError, match='at least one'):
        files.read_many([])


def test_convert_empty_and_failed_input(tmp_path):
    source = tmp_path / 'empty.parquet'
    pq.write_table(pa.table({'id': pa.array([], type=pa.int64())}), source)
    output = tmp_path / 'empty.csv'
    assert files.convert(source, output)['rows'] == 0
    assert files.read(output).num_rows == 0
    broken = tmp_path / 'broken.parquet'
    broken.write_bytes(b'PAR1broken')
    with pytest.raises(pa.ArrowException):
        files.convert(broken, tmp_path / 'failure.csv')
    assert not (tmp_path / 'failure.csv').exists()
    assert not list(tmp_path.glob('.openkl-*'))


def test_filter_to_file_and_validation(data, tmp_path):
    import pyarrow.dataset as ds
    target = tmp_path / 'selected.parquet'
    result = files.filter_to_file(data, target, filter=ds.field('id') == 1, batch_size=1)
    assert result['rows'] == 2
    assert pq.read_table(target).column('id').to_pylist() == [1, 1]
    schema = pq.read_schema(data)
    assert files.validate(data, schema=schema)['rows'] == 3
    assert files.validate(data, schema=pa.schema([('other', pa.int64())]))['valid'] is False
    with pytest.raises(TypeError):
        files.validate(data, schema='invalid')
    with pytest.raises(FileExistsError):
        files.filter_to_file(data, target, filter=ds.field('id') == 2)
    assert pq.read_table(target).num_rows == 2


def test_discovery_batches_and_changes(data, tmp_path):
    import pyarrow.dataset as ds
    assert files.infer_schema(data).equals(pq.read_schema(data))
    assert files.read(data, columns=['id']).num_columns == 1
    assert sum(b.num_rows for b in files.read_batches(data, batch_size=1)) == 3
    assert sum(b.num_rows for b in files.search_rows(data, expression=ds.field('id') == 1)) == 2
    assert files.list_files(tmp_path, pattern='*.parquet') == [data]
    assert files.summarize_folder(tmp_path)['.parquet']['size_bytes'] == data.stat().st_size
    assert files.check_compatibility([data])['compatible']
    assert files.find_corrupt([data]) == []
    snapshot = files.checkpoint([data])
    assert files.changed_files(snapshot) == {'added': [], 'removed': [], 'modified': []}
    data.unlink()
    assert files.changed_files(snapshot)['removed'] == [str(data)]


def test_profile_wrapper(data):
    result = files.profile(data)
    assert result is not None


def test_merge_streams_in_order_and_preserves_existing_files(data, tmp_path):
    second = tmp_path / 'second.parquet'
    pq.write_table(pq.read_table(data).slice(0, 1), second)
    output = tmp_path / 'merged.parquet'
    assert files.merge(iter([data, second]), output, batch_size=1) == {'path': str(output), 'rows': 4}
    assert pq.read_table(output).column('id').to_pylist() == [1, 1, 2, 1]
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        files.merge([data], output)
    assert output.read_bytes() == original
    incompatible = tmp_path / 'other.parquet'
    pq.write_table(pa.table({'other': [1]}), incompatible)
    with pytest.raises(ValueError, match='matching schemas'):
        files.merge([data, incompatible], tmp_path / 'bad.parquet')
    with pytest.raises(ValueError, match='at least one'):
        files.merge([], tmp_path / 'empty.parquet')
    assert not list(tmp_path.glob('.openkl-*'))


def test_file_statistics_and_manifest(data):
    import hashlib
    report = files.inspect_nulls(data, batch_size=1)
    assert report['rows'] == 3
    assert report['columns']['value']['null_count'] == 1
    assert report['columns']['value']['null_fraction'] == pytest.approx(1 / 3)
    assert files.column_stats(data)['id'] == {'min': 1, 'max': 2, 'mean': pytest.approx(4 / 3), 'null_count': 0}
    with pytest.raises(TypeError):
        files.column_stats(data, columns=['value'])
    assert files.check_integrity(data) == {'valid': True, 'rows': 3, 'error': None}
    entry = files.create_manifest([data])[0]
    assert entry['size_bytes'] == data.stat().st_size
    assert entry['schema'].equals(pq.read_schema(data))
    assert entry['sha256'] == hashlib.sha256(data.read_bytes()).hexdigest()


def test_file_integrity_reports_corruption(tmp_path):
    path = tmp_path / 'broken.parquet'
    path.write_bytes(b'PAR1broken')
    result = files.check_integrity(path)
    assert not result['valid']
    assert result['rows'] is None
    assert result['error']
    with pytest.raises(ValueError):
        files.inspect_nulls(path, batch_size=0)


def test_rename_and_cast_columns(data, tmp_path):
    renamed = tmp_path / 'renamed.parquet'
    assert files.rename_columns(data, renamed, mapping={'id': 'identifier'})['rows'] == 3
    assert pq.read_table(renamed).schema.names == ['identifier', 'value']
    cast = tmp_path / 'cast.parquet'
    assert files.cast_columns(data, cast, types={'id': pa.float64()})['rows'] == 3
    assert pq.read_table(cast).schema.field('id').type == pa.float64()
    with pytest.raises(KeyError):
        files.rename_columns(data, tmp_path / 'bad.parquet', mapping={'missing': 'name'})
    with pytest.raises(ValueError):
        files.rename_columns(data, tmp_path / 'bad.parquet', mapping={'id': 'value'})
    with pytest.raises(TypeError):
        files.cast_columns(data, tmp_path / 'bad.parquet', types={'id': 'int32'})
    assert not (tmp_path / 'bad.parquet').exists()


def test_integrity_unknown_format(tmp_path):
    path = tmp_path / 'unknown'
    path.write_bytes(b'not a dataset')
    assert files.check_integrity(path)['valid'] is False


def test_sort_aggregate_and_join_to_file(data, tmp_path):
    sorted_path = tmp_path / 'sorted.parquet'
    files.sort_to_file(data, sorted_path, by=[('id', 'descending')])
    assert pq.read_table(sorted_path).column('id').to_pylist() == [2, 1, 1]
    aggregated = tmp_path / 'grouped.parquet'
    files.aggregate_to_file(data, aggregated, by=['id'], metrics=[('id', 'count')])
    assert sorted(pq.read_table(aggregated).to_pylist(), key=lambda row: row['id']) == [
        {'id': 1, 'id_count': 2}, {'id': 2, 'id_count': 1}]
    right = tmp_path / 'right.parquet'
    pq.write_table(pa.table({'id': [1, 2], 'category': ['A', 'B']}), right)
    joined = tmp_path / 'joined.parquet'
    assert files.join_to_file(data, right, joined, on='id')['rows'] == 3
    assert sorted(pq.read_table(joined).column('category').to_pylist()) == ['A', 'A', 'B']


def test_cardinality_and_compression(data, tmp_path):
    assert files.inspect_cardinality(data) == {'id': 2, 'value': 2}
    output = tmp_path / 'compressed.parquet'
    assert files.compress(data, output, codec='zstd')['rows'] == 3
    assert pq.read_table(output).equals(pq.read_table(data))
    assert pq.ParquetFile(output).metadata.row_group(0).column(0).compression == 'ZSTD'
    with pytest.raises(ValueError):
        files.compress(data, tmp_path / 'bad.csv')


def test_sample_reproducible_without_replacement(tmp_path):
    source = tmp_path / 'source.parquet'
    pq.write_table(pa.table({'id': list(range(100))}), source)
    first, second = tmp_path / 'a.parquet', tmp_path / 'b.parquet'
    assert files.sample(source, first, rows=15, seed=42)['rows'] == 15
    files.sample(source, second, rows=15, seed=42)
    a = pq.read_table(first).column('id').to_pylist()
    assert a == pq.read_table(second).column('id').to_pylist()
    assert len(set(a)) == 15
    with pytest.raises(ValueError):
        files.sample(source, tmp_path / 'bad.parquet', rows=-1)


def test_constraints_and_audit(data, tmp_path):
    rules = {'id': {'unique': True, 'not_null': True}, 'value': {'not_null': True}}
    checked = files.check_constraints(data, rules=rules)
    assert not checked['valid']
    assert checked['columns']['id']['duplicate_values'] == 1
    assert checked['columns']['value']['null_count'] == 1
    report = files.audit(data, rules=rules, batch_size=1)
    assert report['integrity']['valid']
    assert report['nulls']['rows'] == 3
    assert not report['constraints']['valid']
    with pytest.raises(ValueError):
        files.check_constraints(data, rules={'id': {'unknown': True}})
    bad = tmp_path / 'broken.parquet'
    bad.write_bytes(b'PAR1broken')
    assert not files.audit(bad)['integrity']['valid']


def test_compare_and_deduplicate(tmp_path):
    old = tmp_path / 'old.parquet'
    new = tmp_path / 'new.parquet'
    pq.write_table(pa.table({'id': [1, 2], 'value': ['a', 'b']}), old)
    pq.write_table(pa.table({'id': [2, 3], 'value': ['B', 'c']}), new)
    diff = files.compare_data(old, new, keys=['id'])
    assert diff['added'] == [{'id': 3, 'value': 'c'}]
    assert diff['removed'] == [{'id': 1, 'value': 'a'}]
    assert diff['changed'][0]['columns'] == ['value']
    duplicated = tmp_path / 'duplicated.parquet'
    pq.write_table(pa.table({'id': [1, 1, 2], 'value': ['first', 'second', 'third']}), duplicated)
    output = tmp_path / 'unique.parquet'
    assert files.deduplicate(duplicated, output, keys=['id'])['removed_rows'] == 1
    assert pq.read_table(output).column('value').to_pylist() == ['first', 'third']
    with pytest.raises(ValueError, match='unique'):
        files.compare_data(old, duplicated, keys=['id'])


def test_comparison_and_constraints_edge_cases(tmp_path):
    old = tmp_path / 'old.parquet'
    new = tmp_path / 'new.parquet'
    pq.write_table(pa.table({'id': [1, 2], 'x': [float('nan'), 2.0]}), old)
    pq.write_table(pa.table({'id': [1, 2], 'x': [float('nan'), 3.0]}), new)
    diff = files.compare_data(old, new, keys='id')
    assert len(diff['changed']) == 1
    assert diff['changed'][0]['key'] == (2,)
    nulls = tmp_path / 'nulls.parquet'
    pq.write_table(pa.table({'id': pa.array([1, None], type=pa.int64())}), nulls)
    assert files.check_constraints(nulls, rules={'id': {'unique': True}})['valid']
    assert not files.check_constraints(nulls, rules={'id': {'not_null': True}})['valid']
    with pytest.raises(ValueError, match='non-null'):
        files.deduplicate(nulls, tmp_path / 'out.parquet', keys='id')
