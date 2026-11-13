"""Explicit disk-backed CPU analytics using Python's SQLite engine.

This API is separate from eager DataFrame and LazyFrame execution. Cache size
is a tuning parameter, not a hard process-memory limit.
"""

import csv
import math
import sqlite3
import pickle
from pathlib import Path
import subprocess
import sys
from contextlib import contextmanager


def _identifier(name):
    if not isinstance(name, str) or not name or "\0" in name:
        raise ValueError("Identifiers must be nonempty strings without NUL")
    return '"' + name.replace('"', '""') + '"'


class DiskDataset:
    """A persistent SQLite database for streaming CSV ingestion and SQL queries.

    Use as a context manager. CSV schema is required: column names map to
    ``int64``, ``float64``, or ``string``. Empty fields become NULL by default.
    Query batches are lists of tuples, preserving Python int and None values.
    """

    def __init__(self, path, *, cache_mib=16):
        if isinstance(cache_mib, bool) or not isinstance(cache_mib, int) or cache_mib < 1:
            raise ValueError("cache_mib must be a positive integer")
        if str(path) == ":memory:":
            raise ValueError("DiskDataset requires an on-disk database path")
        self._path = Path(path).resolve()
        self._cache_mib = cache_mib
        self._connection = sqlite3.connect(str(self._path))
        self._connection.execute(f"PRAGMA cache_size=-{cache_mib * 1024}")
        self._connection.execute("PRAGMA temp_store=FILE")
        self._connection.execute("PRAGMA mmap_size=0")
        self._query_active = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self._connection.close()

    @property
    def custom(self):
        """Exact batch profiling and contract validation of read-only query results."""
        from..analytics.custom.batch import DiskDiagnostics
        return DiskDiagnostics(self)

    @staticmethod
    def _batch_size(value):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("batch_size must be a positive integer")
        return value

    def import_csv(self, path, name, schema, *, batch_size=4096, null_values=("",)):
        """Atomically create a table from CSV; roll back on any invalid field.

        Headers and field counts must exactly match schema order. Integers must
        fit signed 64 bits; nonfinite floats are rejected. Existing tables are
        never overwritten. Memory also depends on the largest individual row.
        """
        self._batch_size(batch_size)
        if self._query_active:
            raise RuntimeError("Close the active query before importing")
        if not schema or any(dtype not in ("int64", "float64", "string") for dtype in schema.values()):
            raise ValueError("schema must map columns to int64, float64, or string")
        columns = list(schema)
        table = _identifier(name)
        types = {"int64": "INTEGER", "float64": "REAL", "string": "TEXT"}
        fields = ", ".join(f"{_identifier(c)} {types[schema[c]]}" for c in columns)
        insert = f"INSERT INTO {table} VALUES ({','.join('?' for _ in columns)})"
        nulls = frozenset(null_values)
        count = 0
        # Explicit SAVEPOINT makes DDL and all batches one atomic operation.
        self._connection.execute("SAVEPOINT openkl_import")
        try:
            self._connection.execute(f"CREATE TABLE {table} ({fields})")
            with open(path, newline="", encoding="utf-8") as source:
                reader = csv.reader(source, strict=True)
                if next(reader, None) != columns:
                    raise ValueError("CSV header must exactly match schema columns and order")
                batch = []
                for line, row in enumerate(reader, 2):
                    if len(row) != len(columns):
                        raise ValueError(f"CSV record {line}: incorrect field count")
                    values = []
                    for column, value in zip(columns, row):
                        dtype = schema[column]
                        try:
                            if value in nulls:
                                parsed = None
                            elif dtype == "int64":
                                parsed = int(value)
                                if not -(2**63) <= parsed < 2**63:
                                    raise ValueError("outside signed int64 range")
                            elif dtype == "float64":
                                parsed = float(value)
                                if not math.isfinite(parsed):
                                    raise ValueError("nonfinite float")
                            else:
                                parsed = value
                        except ValueError as error:
                            raise ValueError(f"CSV record {line}, column {column!r}: {error}") from error
                        values.append(parsed)
                    batch.append(tuple(values))
                    count += 1
                    if len(batch) == batch_size:
                        self._connection.executemany(insert, batch)
                        batch.clear()
                if batch:
                    self._connection.executemany(insert, batch)
            self._connection.execute("RELEASE openkl_import")
        except BaseException:
            self._connection.execute("ROLLBACK TO openkl_import")
            self._connection.execute("RELEASE openkl_import")
            raise
        return count

    @contextmanager
    def query_batches(self, sql, parameters=(), *, batch_size=4096):
        """Yield an iterator of tuple batches from one read-only SQL statement.

        Use ``with dataset.query_batches(...) as batches`` so early termination
        closes the cursor. SQL follows SQLite semantics, including integer
        division, NULL handling, and integer SUM overflow errors.
        """
        self._batch_size(batch_size)
        if self._query_active:
            raise RuntimeError("Only one query context may be active")
        # Also verifies that the dataset has not been closed.
        self._connection.execute("SELECT 1")
        self._query_active = True
        process = None
        try:
            process = subprocess.Popen(
                [sys.executable, "-I", str(Path(__file__).with_name("_dataset_worker.py"))],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            )
            pickle.dump({"uri": self._path.as_uri() + "?mode=ro",
                         "cache_mib": self._cache_mib, "sql": sql,
                         "parameters": parameters, "batch_size": batch_size}, process.stdin)
            process.stdin.close()
            def receive():
                try:
                    kind, value = pickle.load(process.stdout)
                except EOFError as error:
                    raise RuntimeError("Disk query worker exited before completing results") from error
                if kind == "error":
                    raise value
                return kind, value
            # Start execution before yielding, so SQL errors occur at entry.
            first = receive()
            def batches():
                kind, value = first
                while kind != "done":
                    yield value
                    kind, value = receive()
            yield batches()
        finally:
            if process is not None:
                if process.poll() is None:
                    process.terminate()
                process.wait()
                process.stdout.close()
                if not process.stdin.closed:
                    process.stdin.close()
            self._query_active = False
