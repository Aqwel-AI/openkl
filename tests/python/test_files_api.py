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


def test_split_streaming_limits_and_no_overwrite(tmp_path):
    source = tmp_path / 'input.parquet'
    pq.write_table(pa.table({'id': list(range(11))}), source)
    output = tmp_path / 'parts'
    result = files.split(source, output, rows=3, batch_size=5)
    assert result['rows'] == 11
    assert [pq.read_table(p).num_rows for p in result['files']] == [3, 3, 3, 2]
    assert sum((pq.read_table(p).column('id').to_pylist() for p in result['files']), []) == list(range(11))
    with pytest.raises(FileExistsError):
        files.split(source, output, rows=2)
    assert len(list(output.iterdir())) == 4
    assert not list(tmp_path.glob('.openkl-split-*'))


def test_split_csv_empty_and_invalid(tmp_path):
    empty = tmp_path / 'empty.parquet'
    pq.write_table(pa.table({'id': pa.array([], type=pa.int64())}), empty)
    result = files.split(empty, tmp_path / 'empty-parts', rows=2, format='csv')
    assert result['rows'] == 0
    assert len(result['files']) == 1
    assert csv.read_csv(result['files'][0]).num_rows == 0
    with pytest.raises(ValueError):
        files.split(empty, tmp_path / 'invalid', rows=0)
    with pytest.raises(ValueError):
        files.split(empty, tmp_path / 'invalid', rows=2, format='json')
    assert not (tmp_path / 'invalid').exists()


def test_split_cleans_up_failed_publication(tmp_path, monkeypatch):
    import os
    source = tmp_path / 'input.parquet'
    pq.write_table(pa.table({'id': [1, 2, 3]}), source)
    output = tmp_path / 'parts'
    link = os.link
    calls = []

    def fail_second(source_path, output_path):
        calls.append(output_path)
        if len(calls) == 2:
            raise OSError('injected link failure')
        return link(source_path, output_path)

    monkeypatch.setattr(os, 'link', fail_second)
    with pytest.raises(OSError, match='injected link failure'):
        files.split(source, output, rows=1)
    assert not output.exists()
    assert not list(tmp_path.glob('.openkl-split-*'))


def test_split_csv_input_to_csv_in_order(tmp_path):
    source = tmp_path / 'input.csv'
    csv.write_csv(pa.table({'id': list(range(7))}), source)
    result = files.split(source, tmp_path / 'parts', rows=3, format='csv', batch_size=2)
    parts = [csv.read_csv(path) for path in result['files']]
    assert [part.num_rows for part in parts] == [3, 3, 1]
    assert sum((part.column('id').to_pylist() for part in parts), []) == list(range(7))


def test_range_constraints_ignore_null_and_validate_rules(tmp_path):
    path = tmp_path / 'numbers.parquet'
    pq.write_table(pa.table({'x': [None, 0, 5, 20]}), path)
    report = files.check_constraints(path, rules={'x': {'min': 1, 'max': 10}})
    assert not report['valid']
    assert report['columns']['x']['min_violations'] == 1
    assert report['columns']['x']['max_violations'] == 1
    with pytest.raises(ValueError):
        files.check_constraints(path, rules={'x': {'min': 10, 'max': 1}})


def test_inspect_outliers_excludes_null_and_nonfinite(tmp_path):
    path = tmp_path / 'values.parquet'
    pq.write_table(pa.table({'x': [1., 2., 2., 3., 100., None, float('nan')]}), path)
    report = files.inspect_outliers(path, column='x')
    assert report['method'] == 'iqr'
    assert report['outliers'].column('x').to_pylist() == [100.0]
    with pytest.raises(ValueError):
        files.inspect_outliers(path, column='x', multiplier=-1)


def test_explain_scan_uses_existing_parquet_planner(data):
    report = files.explain_scan(data, filters=[('id', '>', 99)])
    assert report['row_groups_pruned'] == 1
    assert report['candidate_rows'] == 0


def test_partition_streams_to_hive_directories(tmp_path):
    import pyarrow.dataset as ds
    source = tmp_path / 'source.parquet'
    pq.write_table(pa.table({'region': ['east', 'west', 'east'], 'id': [1, 2, 3]}), source)
    report = files.partition(source, tmp_path / 'out', by=['region'], rows_per_file=1, batch_size=1)
    output = Path(report['path'])
    assert report['files'] == 3
    table = ds.dataset(output, format='parquet', partitioning='hive').to_table()
    assert sorted(table.column('id').to_pylist()) == [1, 2, 3]
    assert sorted(table.column('region').to_pylist()) == ['east', 'east', 'west']
    with pytest.raises(ValueError):
        files.partition(source, tmp_path / 'bad', by=['region'], batch_size=0)


def test_mask_columns_explicit_rules(tmp_path):
    source = tmp_path / 'people.parquet'
    pq.write_table(pa.table({'id': [1, 2], 'email': ['a@example.com', 'b@example.com'], 'name': ['A', 'B']}), source)
    out = tmp_path / 'masked.parquet'
    result = files.mask_columns(source, out, rules={'email': {'mode': 'null'}, 'name': {'mode': 'constant', 'value': 'redacted'}})
    assert result['rows'] == 2
    table = pq.read_table(out)
    assert table.column('email').to_pylist() == [None, None]
    assert table.column('name').to_pylist() == ['redacted', 'redacted']
    assert table.column('id').to_pylist() == [1, 2]
    with pytest.raises(ValueError):
        files.mask_columns(source, tmp_path / 'bad.parquet', rules={'email': {'mode': 'unknown'}})
    assert not (tmp_path / 'bad.parquet').exists()


def test_normalize_explicit_text_rules(data, tmp_path):
    source = tmp_path / 'input.parquet'
    pq.write_table(pa.table({'text': ['  HELLO ', None, ' École '], 'id': [1, 2, 3]}), source)
    out = tmp_path / 'clean.parquet'
    assert files.normalize(source, out, rules={'text': {'trim': True, 'lower': True}})['rows'] == 3
    result = pq.read_table(out)
    assert result.column('text').to_pylist() == ['hello', None, 'école']
    assert result.column('id').to_pylist() == [1, 2, 3]
    with pytest.raises(ValueError):
        files.normalize(source, tmp_path / 'bad.parquet', rules={'text': {'unsafe': True}})
    with pytest.raises(TypeError):
        files.normalize(source, tmp_path / 'bad.parquet', rules={'id': {'trim': True}})


def test_extract_errors_reports_and_preserves_rows(tmp_path):
    source = tmp_path / 'input.parquet'
    pq.write_table(pa.table({'id': [1, 2, 3, 4], 'age': [10, None, -1, 200]}), source)
    result = files.extract_errors(source, tmp_path / 'checked', rules={'age': {'not_null': True, 'min': 0, 'max': 120}})
    assert result['accepted_rows'] == 1 and result['rejected_rows'] == 3
    assert pq.read_table(result['accepted_path']).column('id').to_pylist() == [1]
    assert pq.read_table(result['rejected_path']).column('id').to_pylist() == [2, 3, 4]
    assert [r['row'] for r in result['errors']] == [1, 2, 3]
    assert [r['violations'][0]['rule'] for r in result['errors']] == ['not_null', 'min', 'max']
    with pytest.raises(FileExistsError):
        files.extract_errors(source, tmp_path / 'checked', rules={})
    with pytest.raises(ValueError):
        files.extract_errors(source, tmp_path / 'bad', rules={'age': {'unique': True}})
    assert not (tmp_path / 'bad').exists()


def test_extract_errors_cleans_failed_publication(tmp_path, monkeypatch):
    import os
    source = tmp_path / 'input.parquet'
    pq.write_table(pa.table({'id': [1, 2]}), source)
    output = tmp_path / 'checked'
    link = os.link
    calls = []

    def fail_final_link(src, dst):
        # The two staging writers each use a hard link before final publication.
        if str(dst).startswith(str(output)):
            calls.append(dst)
            if len(calls) == 2:
                raise OSError('injected publish failure')
        return link(src, dst)

    monkeypatch.setattr(os, 'link', fail_final_link)
    with pytest.raises(OSError, match='injected publish failure'):
        files.extract_errors(source, output, rules={'id': {'min': 2}})
    assert not output.exists()
    assert not list(tmp_path.glob('.openkl-validation-*'))


def test_allowed_constraint_and_error_extraction(tmp_path):
    source = tmp_path / 'input.parquet'
    pq.write_table(pa.table({'status': ['open', 'closed', 'unknown', None]}), source)
    rule = {'status': {'allowed': ['open', 'closed'], 'not_null': True}}
    result = files.check_constraints(source, rules=rule)
    assert result['columns']['status']['allowed_violations'] == 1
    assert result['columns']['status']['null_count'] == 1
    extracted = files.extract_errors(source, tmp_path / 'checked', rules=rule)
    assert extracted['rejected_rows'] == 2
    assert [item['violations'][0]['rule'] for item in extracted['errors']] == ['allowed', 'not_null']
    with pytest.raises(ValueError):
        files.check_constraints(source, rules={'status': {'allowed': [None]}})
    with pytest.raises(TypeError):
        files.check_constraints(source, rules={'status': {'allowed': 'open'}})


def test_find_duplicate_rows_including_nulls_and_nans(tmp_path):
    source = tmp_path / 'dupes.parquet'
    pq.write_table(pa.table({'key': [1., 1., None, None, float('nan'), float('nan'), 7.],
                             'row': list(range(7))}), source)
    result = files.find_duplicates(source, keys='key', return_rows=True)
    assert result.column('row').to_pylist() == [0, 1, 2, 3, 4, 5]
    assert files.find_duplicates(source, keys='key').num_rows == 3


def test_reconcile_schema_safe_union_and_exact_policies(tmp_path):
    first, second = tmp_path / 'first.parquet', tmp_path / 'second.parquet'
    pq.write_table(pa.table({'id': pa.array([1], type=pa.int32()), 'a': ['x']}), first)
    pq.write_table(pa.table({'id': pa.array([2], type=pa.int64()), 'b': [True]}), second)
    out = tmp_path / 'union.parquet'
    result = files.reconcile_schema([first, second], out)
    table = pq.read_table(out)
    assert result['rows'] == 2
    assert table.schema.field('id').type == pa.int64()
    assert table.to_pylist() == [{'id': 1, 'a': 'x', 'b': None}, {'id': 2, 'a': None, 'b': True}]
    with pytest.raises(ValueError, match='column'):
        files.reconcile_schema([first, second], tmp_path / 'bad.parquet', columns_policy='exact')
    with pytest.raises(TypeError, match='types'):
        files.reconcile_schema([first, second], tmp_path / 'bad.parquet', type_policy='exact')


def test_benchmark_and_estimate_report_limits(data):
    benchmark = files.benchmark(data, batch_size=1)
    assert benchmark['rows'] == 3
    assert benchmark['file_bytes'] == data.stat().st_size
    assert benchmark['seconds'] > 0
    assert benchmark['bytes_per_second'] > 0
    estimate = files.estimate_output_size(data, format='parquet', sample_rows=2)
    assert estimate['total_rows'] == 3 and estimate['sample_rows'] == 2
    assert estimate['sample_bytes'] > 0 and estimate['estimated_bytes'] >= estimate['sample_bytes']
    with pytest.raises(ValueError):
        files.estimate_output_size(data, format='unknown')


def test_encoding_detection_and_conversion(tmp_path):
    source = tmp_path / 'latin.txt'
    source.write_bytes('café\r\n'.encode('cp1252'))
    result = files.check_encoding(source)
    assert not result['utf8_valid']
    assert result['invalid_utf8_offsets'] == [3]
    out = tmp_path / 'utf8.txt'
    files.convert_encoding(source, out, source_encoding='cp1252', target_encoding='utf-8', chunk_chars=1)
    assert out.read_bytes() == 'café\r\n'.encode('utf-8')
    assert files.check_encoding(out)['utf8_valid']
    bom = tmp_path / 'utf16.txt'
    bom.write_bytes('hello'.encode('utf-16'))
    assert files.check_encoding(bom)['suggested_encoding'] in {'utf-16-le', 'utf-16-be'}
    with pytest.raises(UnicodeDecodeError):
        files.convert_encoding(source, tmp_path / 'bad.txt', source_encoding='utf-8')
    assert not (tmp_path / 'bad.txt').exists()
    assert not list(tmp_path.glob('.openkl-text-*'))
    with pytest.raises(FileExistsError):
        files.convert_encoding(source, out, source_encoding='cp1252')
    assert out.read_bytes() == 'café\r\n'.encode('utf-8')


@pytest.mark.parametrize('raw', [b'', b'ascii', '😀 café'.encode(), b'\xc0\x80', b'\xed\xa0\x80', b'\xf4\x90\x80\x80', b'\xe2\x82', b'\x80', b'\xf0\x9f\x98\x80'])
def test_utf8_validation_matches_python(tmp_path, raw):
    path = tmp_path / 'bytes'
    path.write_bytes(raw)
    try:
        raw.decode('utf-8')
        valid = True
    except UnicodeDecodeError:
        valid = False
    assert files.check_encoding(path)['utf8_valid'] is valid


def test_repair_csv_skips_wrong_field_counts_and_preserves_values(tmp_path):
    source = tmp_path / 'bad.csv'
    source.write_text('id,name\n001,Alice\n002,Bob,extra\n003,"Hello, world"\n', encoding='utf-8')
    output = tmp_path / 'repaired.csv'
    report = files.repair_csv(source, output, on_invalid='skip')
    assert report['kept_rows'] == 2 and report['skipped_rows'] == 1
    assert report['rejections'][0]['actual_columns'] == 3
    with output.open(newline='', encoding='utf-8') as stream:
        import csv as pycsv
        assert list(pycsv.reader(stream)) == [['id', 'name'], ['001', 'Alice'], ['003', 'Hello, world']]
    with pytest.raises(FileExistsError):
        files.repair_csv(source, output, on_invalid='skip')
    with pytest.raises(ValueError):
        files.repair_csv(source, tmp_path / 'other.csv', on_invalid='guess')
    assert not list(tmp_path.glob('.openkl-repair-*'))


def test_sensitive_column_suggestions_are_not_guarantees(tmp_path):
    source = tmp_path / 'people.parquet'
    pq.write_table(pa.table({'contact': ['one@example.com', 'hello'], 'phone': [123, 456], 'other': ['x', 'y']}), source)
    result = files.detect_sensitive_columns(source, sample_rows=2)
    assert result['sample_rows'] == 2
    found = {entry['column']: entry for entry in result['suggestions']}
    assert found['contact']['email_like_sample_values'] == 1
    assert 'phone' in found and 'other' not in found
    with pytest.raises(ValueError):
        files.detect_sensitive_columns(source, sample_rows=0)


def test_integrity_parquet_checksums_detect_page_damage(tmp_path):
    path = tmp_path / 'checksummed.parquet'
    pq.write_table(pa.table({'id': list(range(200))}), path,
                   write_page_checksum=True, compression='NONE', use_dictionary=False)
    assert files.check_integrity(path, verify_checksums=True)['valid']
    page = pq.ParquetFile(path).metadata.row_group(0).column(0).data_page_offset
    raw = bytearray(path.read_bytes())
    raw[page + 100] ^= 0x01
    path.write_bytes(raw)
    report = files.check_integrity(path, verify_checksums=True)
    assert not report['valid']
    assert report['error']


def test_repair_csv_preserves_multiline_text(tmp_path):
    import csv as pycsv
    source = tmp_path / 'multiline.csv'
    source.write_text('id,note\n001,"hello\nworld"\n002,ok\n', encoding='utf-8')
    output = tmp_path / 'result.csv'
    report = files.repair_csv(source, output, on_invalid='skip')
    assert report['kept_rows'] == 2 and report['skipped_rows'] == 0
    with output.open(newline='', encoding='utf-8') as stream:
        assert list(pycsv.reader(stream)) == [['id', 'note'], ['001', 'hello\nworld'], ['002', 'ok']]


def test_streaming_cast_failure_keeps_destination_unpublished(tmp_path):
    source, output = tmp_path / 'source.parquet', tmp_path / 'output.parquet'
    pq.write_table(pa.table({'id': [1, 2, 1000]}), source)
    with pytest.raises(pa.ArrowInvalid):
        files.cast_columns(source, output, types={'id': pa.int8()}, batch_size=1)
    assert not output.exists()
    assert not list(tmp_path.glob('.openkl-*'))

    assert files.rename_columns(source, output, mapping={'id': 'key'}, batch_size=1)['rows'] == 3
    assert pq.read_table(output).to_pydict() == {'key': [1, 2, 1000]}


def test_reconcile_union_null_fills_an_absent_required_field(tmp_path):
    old, new, output = (tmp_path / name for name in ('old.parquet', 'new.parquet', 'union.parquet'))
    schema = pa.schema([pa.field('id', pa.int64(), nullable=False)])
    pq.write_table(pa.Table.from_pydict({'id': [1]}, schema=schema), old)
    pq.write_table(pa.table({'label': ['new']}), new)
    report = files.reconcile_schema([old, new], output, batch_size=1)
    assert report['schema'].field('id').nullable
    assert pq.read_table(output).to_pydict() == {'id': [1, None], 'label': [None, 'new']}


def test_version_report_contract_and_html(tmp_path):
    old, new = tmp_path / 'old.parquet', tmp_path / '<new>.parquet'
    pq.write_table(pa.table({'id': [1, 2], 'text': ['before', 'gone'], 'legacy': [1, 2]}), old)
    pq.write_table(pa.table({'text': ['<script>', None], 'id': [1, 3], 'flag': [True, False]}), new)
    diff = files.compare_versions(old, new, keys='id', batch_size=1)
    assert diff['schema']['added_columns'] == ['flag']
    assert diff['schema']['missing_columns'] == ['legacy']
    assert diff['schema']['column_order_changed']
    assert diff['rows']['changed'][0]['after']['text'] == '<script>'
    assert diff['rows']['added'] == [{'id': 3, 'text': None}]
    assert diff['rows']['removed'] == [{'id': 2, 'text': 'gone'}]
    assert diff['quality']['null_deltas'] == {'id': 0, 'text': 1}

    report = files.validate_contract(new, contract={
        'id': {'dtype': 'int64', 'unique': True, 'min': 2},
        'text': {'not_null': True},
        'legacy': {'required': False},
        'expected': {},
    })
    assert not report['valid']
    assert report['schema_failures'] == [{'column': 'expected', 'rule': 'required'}]
    assert report['constraints']['id']['min_violations'] == 1
    assert report['constraints']['text']['null_count'] == 1

    page = files.audit_report(new, keys=iter(['id']), previous=old)
    assert '<script>' not in page and '&lt;script&gt;' in page
    assert '<summary>Duplicate keys</summary>' in page


def test_filesystem_scan_and_incremental_conversion(data, tmp_path):
    import pyarrow.dataset as ds
    from pyarrow.fs import LocalFileSystem

    options = {'filesystem': LocalFileSystem(), 'columns': ['value'],
               'filter': ds.field('id') == 2, 'batch_size': 1}
    batches = files.read_batches(data, **options)
    assert pa.Table.from_batches(list(batches)).to_pydict() == {'value': ['c']}
    scan = files.scan_diagnostics(data, **options)
    assert scan['rows'] == 1 and scan['columns'] == ['value'] and scan['device'] == 'cpu'

    outputs = tmp_path / 'outputs'
    first = files.convert_changed([data], outputs, batch_size=1)[str(data.resolve())]
    assert first['converted']
    second = files.convert_changed([data], outputs)[str(data.resolve())]
    assert not second['converted'] and second['path'] == first['path']
    pq.write_table(pa.table({'id': [8]}), data)
    latest = files.convert_changed([data], outputs)[str(data.resolve())]
    assert latest['converted'] and latest['path'] != first['path']
    assert pq.read_table(latest['path']).to_pydict() == {'id': [8]}
    assert files.convert_changed([], outputs) == {}
