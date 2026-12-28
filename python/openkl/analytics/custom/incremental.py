"""Transactional grouped sum/count refreshes over local Parquet partitions."""

import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from .reports import dumps, loads
from .refresh_view import PartitionRefreshReport


def _combine(partitions):
    """Recombine cached partition aggregates, avoiding lossy subtraction."""
    groups = {}
    for path in sorted(partitions):
        for key, (total, count) in partitions[path].items():
            values, previous = groups.setdefault(key, ([], 0))
            values.append(total)
            groups[key] = values, previous + count
    result = {}
    for key, (values, count) in groups.items():
        total = math.fsum(values) if any(isinstance(v, float) for v in values) else sum(values)
        if isinstance(total, float) and not math.isfinite(total):
            raise OverflowError('Combined group total overflowed')
        result[key] = total, count
    return result


class PartitionRollup:
    """Cache per-partition numeric sums and non-null counts.

    Pass ``allow_updates=True`` to reconcile replaced and removed files. The
    default retains append-only checks. Refresh always takes the complete list
    of current local files and commits only after all reads and checks succeed.
    Cached state scales with the number of groups in each partition.
    """

    def __init__(self, *, by, value, allow_updates=False):
        self._by = [by] if isinstance(by, str) else list(by)
        if not self._by or not all(isinstance(name, str) and name for name in self._by):
            raise ValueError('Group column names must be nonempty strings')
        if len(set(self._by)) != len(self._by):
            raise ValueError('Use one or more distinct group columns')
        if not isinstance(value, str) or not value:
            raise ValueError('Value column name must be a nonempty string')
        if value in self._by or set(self._by) & {f'{value}_sum', f'{value}_count'}:
            raise ValueError('Value and result names must differ from group columns')
        if not isinstance(allow_updates, bool):
            raise TypeError('allow_updates must be a bool')
        self._value = value
        self._allow_updates = allow_updates
        self._files = {}
        self._partitions = {}
        self._totals = {}
        self._schema = None
        self._lock = Lock()

    @staticmethod
    def _signature(path):
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def refresh(self, paths):
        """Reconcile a complete file list; unchanged partition data is reused.

        Change detection uses local file metadata, not content hashes. Inputs
        must remain stable for the duration of the call. Missing paths in the
        supplied list are errors; omit deleted files from the list explicitly.
        """
        with self._lock:
            return self._refresh(paths)

    def save(self, path):
        """Atomically replace a checkpoint containing config and cached aggregates."""
        path = Path(path)
        with self._lock:
            state = {'version': 1 if self._partitions is None else 2,
                     'by': self._by, 'value': self._value, 'schema': self._schema,
                     'files': {str(file): sig for file, sig in self._files.items()},
                     'totals': self._totals}
            if self._partitions is not None:
                state.update(allow_updates=self._allow_updates,
                             partitions={str(file): groups for file, groups in self._partitions.items()})
            elif self._allow_updates:
                raise RuntimeError('Refresh the legacy checkpoint before saving update-enabled state')
            encoded = dumps(state) + '\n'
        temp = None
        try:
            with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
                temp = Path(stream.name)
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path, *, allow_updates=None):
        """Restore v1/v2 state, optionally overriding the stored update policy.

        Legacy v1 checkpoints have no partition aggregates. Their first
        successful refresh rereads current files once, then saves as v2.
        """
        state = loads(Path(path).read_text(encoding='utf-8'))
        common = {'version', 'by', 'value', 'schema', 'files', 'totals'}
        if not isinstance(state, dict) or type(state.get('version')) is not int or state['version'] not in (1, 2):
            raise ValueError('Unsupported partition rollup checkpoint')
        version = state['version']
        expected = common if version == 1 else common | {'allow_updates', 'partitions'}
        if set(state) != expected:
            raise ValueError('Invalid checkpoint fields')
        stored_policy = state.get('allow_updates', False)
        if not isinstance(stored_policy, bool):
            raise ValueError('Invalid checkpoint update policy')
        rollup = cls(by=state['by'], value=state['value'],
                     allow_updates=stored_policy if allow_updates is None else allow_updates)
        schema = state['schema']
        if schema is not None and (not isinstance(schema, tuple) or len(schema) != len(rollup._by) + 1
                                   or any(not isinstance(item, str) for item in schema)):
            raise ValueError('Invalid checkpoint schema')
        if not isinstance(state['files'], dict):
            raise ValueError('Invalid checkpoint files')
        for file, signature in state['files'].items():
            if not isinstance(file, str) or not Path(file).is_absolute():
                raise ValueError('Invalid checkpoint file')
            if not isinstance(signature, tuple) or len(signature) != 5 or any(type(item) is not int for item in signature):
                raise ValueError('Invalid checkpoint file signature')
        rollup._validate_groups(state['totals'])
        if (schema is None) != (not state['files']) or (not state['files'] and state['totals']):
            raise ValueError('Checkpoint files and aggregates disagree')
        if version == 2:
            parts = state['partitions']
            if not isinstance(parts, dict) or set(parts) != set(state['files']):
                raise ValueError('Checkpoint partition files disagree')
            for groups in parts.values():
                rollup._validate_groups(groups)
            partitions = {Path(file): groups for file, groups in parts.items()}
            if _combine(partitions) != state['totals']:
                raise ValueError('Checkpoint partition aggregates disagree with totals')
            rollup._partitions = partitions
        else:
            rollup._partitions = None
        rollup._files = {Path(file): sig for file, sig in state['files'].items()}
        rollup._schema = schema
        rollup._totals = state['totals']
        return rollup

    def _validate_groups(self, groups):
        if not isinstance(groups, dict):
            raise ValueError('Invalid checkpoint aggregates')
        for group, pair in groups.items():
            if not isinstance(group, tuple) or len(group) != len(self._by) or any(
                    type(value) not in (str, bool, int) for value in group):
                raise ValueError('Invalid checkpoint group')
            if (not isinstance(pair, tuple) or len(pair) != 2 or type(pair[0]) not in (int, float)
                    or isinstance(pair[0], float) and not math.isfinite(pair[0])
                    or type(pair[1]) is not int or pair[1] < 0 or pair[1] == 0 and pair[0] != 0):
                raise ValueError('Invalid checkpoint aggregate')

    def _read_partition(self, path, schema):
        import pyarrow as pa
        import pyarrow.parquet as pq

        totals = {}
        with pq.ParquetFile(path) as parquet:
            names = [*self._by, self._value]
            types = tuple(parquet.schema_arrow.field(name).type for name in names)
            current = tuple(map(str, types))
            if schema is not None and schema != current:
                raise TypeError(f'Partition schema changed: {path}')
            if not all(pa.types.is_string(dtype) or pa.types.is_large_string(dtype)
                       or pa.types.is_boolean(dtype) or pa.types.is_integer(dtype) for dtype in types[:-1]):
                raise TypeError('Group keys must be strings, booleans or integers')
            if not (pa.types.is_integer(types[-1]) or pa.types.is_floating(types[-1])):
                raise TypeError('Rollup values must be integers or floating point')
            for batch in parquet.iter_batches(columns=names):
                values = batch.to_pydict()
                for *keys, amount in zip(*(values[name] for name in names)):
                    if None in keys:
                        raise ValueError(f'Null group key in partition: {path}')
                    key = tuple(keys)
                    total, count = totals.get(key, (0, 0))
                    if amount is not None:
                        if isinstance(amount, float) and not math.isfinite(amount):
                            raise ValueError(f'Nonfinite value in partition: {path}')
                        total, count = total + amount, count + 1
                        if isinstance(total, float) and not math.isfinite(total):
                            raise OverflowError(f'Group total overflowed in partition: {path}')
                    totals[key] = total, count
        return totals, current

    def _refresh(self, paths):
        if isinstance(paths, (str, bytes, Path)):
            raise TypeError('Pass a sequence of partition paths')
        files = {Path(path).resolve() for path in paths}
        removed = sorted(self._files.keys() - files)
        if removed and not self._allow_updates:
            raise ValueError('Existing partitions were removed; rebuild the rollup or enable allow_updates')
        signatures = {path: self._signature(path) for path in sorted(files)}
        updated = [path for path in signatures if path in self._files and signatures[path] != self._files[path]]
        if updated and not self._allow_updates:
            raise ValueError('Existing partitions changed; rebuild the rollup or enable allow_updates')
        added = [path for path in signatures if path not in self._files]
        migrated = self._partitions is None
        read = list(signatures) if migrated else sorted([*added, *updated])
        read_set = set(read)
        partitions = {} if migrated else {path: self._partitions[path] for path in signatures
                                         if path not in read_set}
        schema = self._schema if signatures else None
        for path in read:
            partitions[path], schema = self._read_partition(path, schema)
        totals = _combine(partitions)
        if any(self._signature(path) != sig for path, sig in signatures.items()):
            raise ValueError('A partition changed during refresh; retry with stable files')
        changes = []
        for group in dict.fromkeys([*self._totals, *totals]):
            before, after = self._totals.get(group), totals.get(group)
            if before != after:
                changes.append({'group': dict(zip(self._by, group)),
                                'before': None if before is None else {'sum': before[0], 'count': before[1]},
                                'after': None if after is None else {'sum': after[0], 'count': after[1]}})
        rows = [{**dict(zip(self._by, key)), f'{self._value}_sum': total,
                 f'{self._value}_count': count} for key, (total, count) in totals.items()]
        report = PartitionRefreshReport({'groups': rows, 'added_files': list(map(str, added)),
                                 'updated_files': list(map(str, updated)), 'removed_files': list(map(str, removed)),
                                 'read_files': list(map(str, read)),
                                 'reused_files': [str(path) for path in signatures if path not in read_set],
                                 'changed_groups': changes, 'checkpoint_migrated': migrated,
                                 'partition_count': len(signatures)}, name='partition_rollup')
        self._totals, self._files, self._schema, self._partitions = totals, signatures, schema, partitions
        return report
