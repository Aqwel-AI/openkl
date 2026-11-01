import csv
import sqlite3

import pytest
from openkl import DiskDataset


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        csv.writer(handle).writerows(rows)
    return path


def query(dataset, sql, parameters=()):
    with dataset.query_batches(sql, parameters, batch_size=2) as batches:
        return [row for batch in batches for row in batch]


def test_persistent_exact_nullable_query(tmp_path):
    path = tmp_path / "data.db"
    source = write_csv(tmp_path / "data.csv", [
        ["id", "group", "value"], [2**53 + 1, "a", "1.25"],
        [2**53 + 2, "a", ""], [2**53 + 3, "b", "2.5"],
    ])
    with DiskDataset(path, cache_mib=1) as dataset:
        assert dataset.import_csv(source, "facts", {"id": "int64", "group": "string", "value": "float64"}, batch_size=1) == 3
        assert query(dataset, 'SELECT id, value FROM facts ORDER BY id') == [
            (2**53 + 1, 1.25), (2**53 + 2, None), (2**53 + 3, 2.5)]
        assert query(dataset, 'SELECT "group", COUNT(*), SUM(value) FROM facts GROUP BY "group" ORDER BY "group"') == [("a", 2, 1.25), ("b", 1, 2.5)]
        assert query(dataset, 'SELECT a.id FROM facts a JOIN facts b ON a.id=b.id WHERE b.value > ? ORDER BY a.id', (2,)) == [(2**53 + 3,)]
    with DiskDataset(path) as reopened:
        assert query(reopened, "SELECT COUNT(*) FROM facts") == [(3,)]


@pytest.mark.parametrize("bad", [str(2**63), "abc", "1.5"])
def test_import_rolls_back_all_batches(tmp_path, bad):
    source = write_csv(tmp_path / "bad.csv", [["id"], [1], [2], [bad]])
    with DiskDataset(tmp_path / "db") as dataset:
        with pytest.raises(ValueError, match="CSV record"):
            dataset.import_csv(source, "data", {"id": "int64"}, batch_size=1)
        assert query(dataset, "SELECT name FROM sqlite_master WHERE type='table'") == []
        write_csv(source, [["id"], [3]])
        dataset.import_csv(source, "data", {"id": "int64"})
        with pytest.raises(sqlite3.OperationalError):
            dataset.import_csv(source, "data", {"id": "int64"})
        assert query(dataset, "SELECT id FROM data") == [(3,)]


@pytest.mark.parametrize("rows,schema", [
    ([["wrong"], [1]], {"id": "int64"}),
    ([["id"], [1, 2]], {"id": "int64"}),
    ([["id"], ["NaN"]], {"id": "float64"}),
    ([["id"], ["inf"]], {"id": "float64"}),
])
def test_invalid_csv(tmp_path, rows, schema):
    with DiskDataset(tmp_path / "db") as dataset:
        with pytest.raises(ValueError):
            dataset.import_csv(write_csv(tmp_path / "bad.csv", rows), "data", schema)


def test_read_only_and_cursor_cleanup(tmp_path):
    with DiskDataset(tmp_path / "db") as dataset:
        dataset.import_csv(write_csv(tmp_path / "a.csv", [["id"], [1], [2]]), "data", {"id": "int64"})
        for sql in ("DELETE FROM data", "PRAGMA query_only=OFF", "DROP TABLE data", "ATTACH ':memory:' AS extra"):
            with pytest.raises(sqlite3.DatabaseError):
                query(dataset, sql)
        with dataset.query_batches("SELECT * FROM data", batch_size=1) as batches:
            assert next(batches) == [(1,)]
            with pytest.raises(RuntimeError):
                query(dataset, "SELECT 1")
        assert query(dataset, "SELECT COUNT(*) FROM data") == [(2,)]
        with pytest.raises(sqlite3.OperationalError):
            query(dataset, "SELECT missing FROM data")
        assert query(dataset, "SELECT 1") == [(1,)]


def test_quoted_names_and_overflow(tmp_path):
    with DiskDataset(tmp_path / "db") as dataset:
        dataset.import_csv(write_csv(tmp_path / "a.csv", [['a"b'], [2**62], [2**62]]), 't"x', {'a"b': "int64"})
        with pytest.raises(sqlite3.OperationalError, match="overflow"):
            query(dataset, 'SELECT SUM("a""b") FROM "t""x"')


def test_query_does_not_change_application_sqlite_heap_target(tmp_path):
    connection = sqlite3.connect(":memory:")
    try:
        before = connection.execute("PRAGMA soft_heap_limit").fetchone()[0]
        with DiskDataset(tmp_path / "db", cache_mib=1) as dataset:
            assert query(dataset, "SELECT 1") == [(1,)]
        assert connection.execute("PRAGMA soft_heap_limit").fetchone()[0] == before
    finally:
        connection.close()


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_cache(value, tmp_path):
    with pytest.raises(ValueError):
        DiskDataset(tmp_path / "db", cache_mib=value)
