"""Transactional reconciliation of mutable partition sets and checkpoint migration."""
from pathlib import Path

import pytest

pa = pytest.importorskip('pyarrow')
pq = pytest.importorskip('pyarrow.parquet')
pd = pytest.importorskip('pandas')
import openkl as okl
from openkl.analytics.custom.reports import dumps, loads


def write(path, groups, values, dtype=pa.int64()):
    pq.write_table(pa.table({'g': pa.array(groups, type=pa.string()),
                            'v': pa.array(values, type=dtype)}), path)
    return path


def check(rollup, paths):
    result = rollup.refresh(paths)
    if paths:
        expected = pd.read_parquet(list(map(str, paths))).groupby('g').v.agg(v_sum='sum', v_count='count')
        actual = pd.DataFrame(result['groups']).set_index('g').sort_index()
        pd.testing.assert_frame_equal(actual, expected.sort_index(), check_dtype=False)
    else:
        assert result['groups'] == []
    return result


def test_replacement_deletion_addition_and_restart_match_full_recompute(tmp_path, monkeypatch):
    a = write(tmp_path / 'a.parquet', ['x', 'x', 'null'], [3, 7, None])
    b = write(tmp_path / 'b.parquet', ['x', 'y'], [5, 20])
    rollup = okl.PartitionRollup(by='g', value='v', allow_updates=True)
    check(rollup, [a, b])
    checkpoint = tmp_path / 'checkpoint.json'
    rollup.save(checkpoint)
    assert loads(checkpoint.read_text())['version'] == 2
    rollup = okl.PartitionRollup.load(checkpoint)
    reads = []
    original = rollup._read_partition
    def read(path, schema):
        reads.append(path)
        return original(path, schema)
    monkeypatch.setattr(rollup, '_read_partition', read)
    write(a, ['x', 'z'], [100, 30])
    c = write(tmp_path / 'c.parquet', ['x', 'new'], [9, 11])
    report = check(rollup, [a, b, c])
    assert reads == [a, c]
    assert report['updated_files'] == [str(a)] and report['added_files'] == [str(c)]
    assert report['reused_files'] == [str(b)]
    reads.clear()
    a.unlink()
    report = check(rollup, [b, c])
    assert reads == [] and report['removed_files'] == [str(a)]
    assert any(change['group'] == {'g': 'z'} and change['after'] is None for change in report['changed_groups'])
    assert check(rollup, [b, c])['changed_groups'] == []
    assert check(rollup, [])['partition_count'] == 0
    rollup.save(checkpoint)
    check(okl.PartitionRollup.load(checkpoint), [])


def test_default_append_only_policy_and_override(tmp_path):
    path = write(tmp_path / 'data.parquet', ['x'], [1])
    rollup = okl.PartitionRollup(by='g', value='v')
    rollup.refresh([path])
    write(path, ['x'], [2])
    with pytest.raises(ValueError, match='changed'):
        rollup.refresh([path])
    with pytest.raises(ValueError, match='removed'):
        rollup.refresh([])
    checkpoint = tmp_path / 'state.json'
    rollup.save(checkpoint)
    check(okl.PartitionRollup.load(checkpoint, allow_updates=True), [path])
    with pytest.raises(TypeError, match='bool'):
        okl.PartitionRollup(by='g', value='v', allow_updates='yes')


def test_failed_reads_and_schema_changes_do_not_commit(tmp_path):
    a = write(tmp_path / 'a.parquet', ['x'], [5])
    rollup = okl.PartitionRollup(by='g', value='v', allow_updates=True)
    check(rollup, [a])
    baseline = rollup._totals.copy(), rollup._files.copy(), rollup._partitions.copy()
    write(a, ['x'], [10])
    b = write(tmp_path / 'b.parquet', ['bad'], [float('inf')], pa.float64())
    with pytest.raises(TypeError, match='schema'):
        rollup.refresh([a, b])
    assert baseline == (rollup._totals, rollup._files, rollup._partitions)
    write(b, [None], [20])
    with pytest.raises(ValueError, match='Null group'):
        rollup.refresh([a, b])
    assert baseline == (rollup._totals, rollup._files, rollup._partitions)
    write(b, ['y'], [20])
    check(rollup, [a, b])
    with pytest.raises(FileNotFoundError):
        rollup.refresh([a, tmp_path / 'missing.parquet'])
    check(rollup, [a, b])


def test_mid_refresh_file_change_is_detected_and_retry_is_clean(tmp_path, monkeypatch):
    a = write(tmp_path / 'a.parquet', ['x'], [5])
    rollup = okl.PartitionRollup(by='g', value='v', allow_updates=True)
    check(rollup, [a])
    b = write(tmp_path / 'b.parquet', ['x'], [10])
    original = rollup._read_partition
    def mutate(path, schema):
        result = original(path, schema)
        write(a, ['x'], [40])  # Even an otherwise reused file must be rechecked.
        return result
    monkeypatch.setattr(rollup, '_read_partition', mutate)
    with pytest.raises(ValueError, match='during refresh'):
        rollup.refresh([a, b])
    assert rollup._totals == {('x',): (5, 1)}
    monkeypatch.setattr(rollup, '_read_partition', original)
    check(rollup, [a, b])


def test_legacy_checkpoint_migrates_once_and_validates_v2_aggregates(tmp_path, monkeypatch):
    a = write(tmp_path / 'a.parquet', ['x'], [5])
    b = write(tmp_path / 'b.parquet', ['x'], [7])
    legacy = {'version': 1, 'by': ['g'], 'value': 'v', 'schema': ('string', 'int64'),
              'files': {str(a): okl.PartitionRollup._signature(a)}, 'totals': {('x',): (5, 1)}}
    path = tmp_path / 'state.json'
    path.write_text(dumps(legacy))
    rollup = okl.PartitionRollup.load(path, allow_updates=True)
    report = check(rollup, [a, b])
    assert report['checkpoint_migrated'] and report['read_files'] == [str(a), str(b)]
    assert check(rollup, [a, b])['read_files'] == []
    rollup.save(path)
    restored = okl.PartitionRollup.load(path)
    check(restored, [b])
    state = loads(path.read_text())
    state['partitions'][str(a)][('x',)] = (500, 1)
    path.write_text(dumps(state))
    with pytest.raises(ValueError, match='aggregates disagree'):
        okl.PartitionRollup.load(path)


def test_removal_recombines_cached_values_without_subtraction_loss(tmp_path):
    a = write(tmp_path / 'a.parquet', ['x'], [1e16], pa.float64())
    b = write(tmp_path / 'b.parquet', ['x'], [1.], pa.float64())
    rollup = okl.PartitionRollup(by='g', value='v', allow_updates=True)
    rollup.refresh([a, b])
    result = rollup.refresh([b])
    assert result['groups'] == [{'g': 'x', 'v_sum': 1., 'v_count': 1}]
    assert result['read_files'] == []


def test_duplicate_paths_empty_partitions_and_large_integer_sums(tmp_path):
    a = write(tmp_path / 'a.parquet', ['x', 'x'], [2**60 + 1, 2])
    b = write(tmp_path / 'b.parquet', [], [])
    rollup = okl.PartitionRollup(by='g', value='v', allow_updates=True)
    result = rollup.refresh([a, a, b])
    assert result['partition_count'] == 2
    assert result['groups'][0]['v_sum'] == 2**60 + 3
    write(a, ['x'], [2**60 + 5])
    assert rollup.refresh([a, b])['groups'][0]['v_sum'] == 2**60 + 5


def test_nonfinite_and_overflow_leave_previous_state(tmp_path):
    a = write(tmp_path / 'a.parquet', ['x'], [1.], pa.float64())
    rollup = okl.PartitionRollup(by='g', value='v', allow_updates=True)
    rollup.refresh([a])
    write(a, ['x'], [float('inf')], pa.float64())
    with pytest.raises(ValueError, match='Nonfinite'):
        rollup.refresh([a])
    assert rollup._totals == {('x',): (1., 1)}
    write(a, ['x', 'x'], [1e308, 1e308], pa.float64())
    with pytest.raises(OverflowError):
        rollup.refresh([a])
    assert rollup._totals == {('x',): (1., 1)}


def test_atomic_checkpoint_failure_preserves_previous_file(tmp_path, monkeypatch):
    from openkl.analytics.custom import incremental
    a = write(tmp_path / 'a.parquet', ['x'], [1])
    rollup = okl.PartitionRollup(by='g', value='v', allow_updates=True)
    rollup.refresh([a])
    checkpoint = tmp_path / 'state.json'
    rollup.save(checkpoint)
    previous = checkpoint.read_bytes()
    files = set(tmp_path.iterdir())
    def fail(*args):
        raise OSError('simulated replace failure')
    monkeypatch.setattr(incremental.os, 'replace', fail)
    with pytest.raises(OSError, match='simulated'):
        rollup.save(checkpoint)
    assert checkpoint.read_bytes() == previous
    assert set(tmp_path.iterdir()) == files


def test_html_report_bounds_examples_escapes_paths_and_roundtrips(tmp_path):
    from openkl.analytics.custom.refresh_view import PartitionRefreshReport
    a = write(tmp_path / 'unsafe<name>.parquet', ['x', 'y'], [1, 2])
    report = okl.PartitionRollup(by='g', value='v', allow_updates=True).refresh([a])
    html = report.to_html(tmp_path / 'refresh.html', max_examples=1)
    assert 'Refresh only what changed.' in html
    assert 'unsafe&lt;name&gt;' in html and 'unsafe<name>' not in html
    assert 'Showing 1 of 2 changed groups' in html
    assert str(tmp_path) not in report.to_html(show_paths=False)
    assert 'Showing 0 of 2 changed groups' in report.to_html(max_examples=0)
    restored = PartitionRefreshReport.from_json(report.to_json())
    assert restored['groups'] == report['groups']
    assert 'Group movements' in restored.to_html()
    assert 'Group movements' not in report.to_html(fields=['partition_count'])
    assert 'https://' not in html and '<script' not in html
    with pytest.raises(TypeError):
        report.to_html(show_paths='no')
