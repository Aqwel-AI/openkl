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
