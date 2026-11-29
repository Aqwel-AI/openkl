"""In-process grouped sum/count refreshes over append-only Parquet files."""

import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from .reports import WorkflowReport, dumps, loads


class PartitionRollup:
    """Accumulate a sum and a non-null count for one numeric Parquet column.

    Keys must be non-null strings, booleans or integers. Values can be
    integers or finite floats, with nulls excluded from the count.
    Call refresh with the current complete list of local partition files.
    A refresh commits only after all new partitions have been read. Create a
    fresh rollup to rebuild after removing or replacing existing partitions.
    """

    def __init__(self, *, by, value):
        self._by = [by] if isinstance(by, str) else list(by)
        if not self._by or not all(isinstance(name, str) and name for name in self._by):
            raise ValueError("Group column names must be nonempty strings")
        if len(set(self._by)) != len(self._by):
            raise ValueError("Use one or more distinct group columns")
        if not isinstance(value, str) or not value:
            raise ValueError("Value column name must be a nonempty string")
        if value in self._by or set(self._by) & {f"{value}_sum", f"{value}_count"}:
            raise ValueError("Value and result names must differ from group columns")
        self._value = value
        self._files = {}
        self._totals = {}
        self._schema = None
        self._lock = Lock()

    @staticmethod
    def _signature(path):
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def refresh(self, paths):
        """Read new files only and return totals and the files read this run."""
        with self._lock:
            return self._refresh(paths)

    def save(self, path):
        """Atomically save config, processed file signatures and grouped state."""
        path = Path(path)
        with self._lock:
            state = {"version": 1, "by": self._by, "value": self._value,
                     "schema": self._schema, "files": {str(file): sig for file, sig in self._files.items()},
                     "totals": self._totals}
            encoded = dumps(state) + "\n"
        temp = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
                temp = Path(stream.name)
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp, path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        """Restore state. The next refresh verifies all previously processed files."""
        state = loads(Path(path).read_text(encoding="utf-8"))
        fields = {"version", "by", "value", "schema", "files", "totals"}
        if not isinstance(state, dict) or set(state) != fields or state["version"] != 1:
            raise ValueError("Unsupported partition rollup checkpoint")
        rollup = cls(by=state["by"], value=state["value"])
        schema = state["schema"]
        if schema is not None and (not isinstance(schema, tuple) or len(schema) != len(rollup._by) + 1
                                   or any(not isinstance(item, str) for item in schema)):
            raise ValueError("Invalid checkpoint schema")
        if not isinstance(state["files"], dict) or not isinstance(state["totals"], dict):
            raise ValueError("Invalid checkpoint state")
        for path, signature in state["files"].items():
            if not isinstance(path, str) or not Path(path).is_absolute():
                raise ValueError("Invalid checkpoint file")
            if not isinstance(signature, tuple) or len(signature) != 5 or any(type(item) is not int for item in signature):
                raise ValueError("Invalid checkpoint file signature")
        for group, pair in state["totals"].items():
            if not isinstance(group, tuple) or len(group) != len(rollup._by) or any(
                    type(value) not in (str, bool, int) for value in group):
                raise ValueError("Invalid checkpoint group")
            if (not isinstance(pair, tuple) or len(pair) != 2 or type(pair[0]) not in (int, float)
                    or isinstance(pair[0], float) and not math.isfinite(pair[0])
                    or type(pair[1]) is not int or pair[1] < 0):
                raise ValueError("Invalid checkpoint aggregate")
        if (schema is None) != (not state["files"]) or (not state["files"] and state["totals"]):
            raise ValueError("Checkpoint files and aggregates disagree")
        rollup._files = {Path(path): sig for path, sig in state["files"].items()}
        rollup._schema = schema
        rollup._totals = state["totals"]
        return rollup

    def _refresh(self, paths):
        import pyarrow as pa
        import pyarrow.parquet as pq

        if isinstance(paths, (str, bytes, Path)):
            raise TypeError("Pass a sequence of partition paths")
        files = {Path(path).resolve() for path in paths}
        if self._files.keys() - files:
            raise ValueError("Existing partitions were removed; rebuild the rollup")
        signatures = {path: self._signature(path) for path in sorted(files)}
        if any(signatures[path] != sig for path, sig in self._files.items()):
            raise ValueError("Existing partitions changed; rebuild the rollup")

        added = [path for path in signatures if path not in self._files]
        totals = self._totals.copy()
        schema = self._schema
        for path in added:
            with pq.ParquetFile(path) as parquet:
                names = [*self._by, self._value]
                types = tuple(parquet.schema_arrow.field(name).type for name in names)
                current = tuple(map(str, types))
                if schema is not None and schema != current:
                    raise TypeError(f"Partition schema changed: {path}")
                if not all(pa.types.is_string(dtype) or pa.types.is_large_string(dtype)
                           or pa.types.is_boolean(dtype) or pa.types.is_integer(dtype)
                           for dtype in types[:-1]):
                    raise TypeError("Group keys must be strings, booleans or integers")
                if not (pa.types.is_integer(types[-1]) or pa.types.is_floating(types[-1])):
                    raise TypeError("Rollup values must be integers or floating point")
                schema = current
                for batch in parquet.iter_batches(columns=names):
                    values = batch.to_pydict()
                    for *keys, amount in zip(*(values[name] for name in names)):
                        if None in keys:
                            raise ValueError(f"Null group key in partition: {path}")
                        key = tuple(keys)
                        total, count = totals.get(key, (0, 0))
                        if amount is not None:
                            if isinstance(amount, float) and not math.isfinite(amount):
                                raise ValueError(f"Nonfinite value in partition: {path}")
                            total, count = total + amount, count + 1
                            if isinstance(total, float) and not math.isfinite(total):
                                raise OverflowError(f"Group total overflowed in partition: {path}")
                        totals[key] = total, count
        if any(self._signature(path) != sig for path, sig in signatures.items()):
            raise ValueError("A partition changed during refresh; retry with stable files")
        rows = [{**dict(zip(self._by, key)), f"{self._value}_sum": total,
                 f"{self._value}_count": count} for key, (total, count) in totals.items()]
        self._totals, self._files, self._schema = totals, signatures, schema
        return WorkflowReport({"groups": rows, "added_files": [str(path) for path in added],
                               "partition_count": len(signatures)}, name="partition_rollup")
