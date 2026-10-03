import os
import pytest
import numpy as np
import openkl as okl
from openkl.adbc import (
    AdbcDriverType,
    AdbcIngestMode,
    AdbcConnection,
    connect_adbc,
    read_adbc,
    to_adbc,
)


def test_adbc_connect_and_table_lifecycle():
    uri = "memory://analytics_hub"
    conn = connect_adbc(uri)
    assert conn is not None
    assert conn.driver_type == AdbcDriverType.Memory

    df = okl.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "score": [98.5, 92.0, 85.5, 77.0, 99.0],
    })

    written = conn.write_table("students", df._tbl, "create")
    assert written == 5
    assert conn.has_table("students")
    assert "students" in conn.list_tables()

    tbl = conn.get_table("students")
    assert tbl.num_rows == 5
    assert tbl.num_columns == 2

    # Append
    appended = conn.write_table("students", df._tbl, "append")
    assert appended == 5
    assert conn.get_table("students").num_rows == 10

    # Drop
    conn.drop_table("students")
    assert not conn.has_table("students")


def test_adbc_batch_streaming():
    uri = "memory://streaming_hub"
    conn = connect_adbc(uri)

    n_rows = 12000
    df = okl.DataFrame({
        "event_id": np.arange(n_rows, dtype=np.int64),
        "amount": np.linspace(10.0, 500.0, n_rows, dtype=np.float64),
    })

    to_adbc(df, uri, "transactions", mode="create")
    assert conn.has_table("transactions")

    reader = conn.execute_query("SELECT * FROM transactions", batch_size=3000)
    assert reader.has_next()

    total_rows = 0
    batches_count = 0
    while reader.has_next():
        b = reader.next_batch()
        assert b is not None
        batches_count += 1
        total_rows += b.num_rows

    assert total_rows == 12000
    assert batches_count == 4
    assert reader.total_rows_read == 12000
    assert reader.total_batches_read == 4


def test_adbc_read_dataframe():
    uri = "memory://query_hub"
    df = okl.DataFrame({
        "dept_id": [101, 102, 103, 104],
        "budget": [1000000.0, 2500000.0, 750000.0, 1800000.0],
    })

    df.to_adbc(uri, "departments", mode="create")

    res_df = read_adbc(uri, "SELECT * FROM departments")
    assert isinstance(res_df, okl.DataFrame)
    assert len(res_df) == 4
    assert "dept_id" in res_df.columns
    assert "budget" in res_df.columns
    assert res_df["dept_id"].iloc[0] == 101


def test_adbc_sqlite_file_roundtrip(tmp_path):
    db_file = tmp_path / "enterprise.db"
    uri = f"sqlite:///{db_file}"

    df = okl.DataFrame({
        "emp_name": ["Alice", "Bob", "Charlie"],
        "salary": [120000, 95000, 110000],
    })

    # Write to SQLite via ADBC
    df.to_adbc(uri, "employees", mode="create")
    assert os.path.exists(db_file)

    # Read back via ADBC
    res_df = read_adbc(uri, "SELECT * FROM employees")
    assert len(res_df) == 3
    assert "emp_name" in res_df.columns
    assert "salary" in res_df.columns


def test_adbc_accessor():
    uri = "memory://accessor_hub"
    df = okl.DataFrame({
        "metric": ["cpu", "ram", "disk"],
        "usage": [45.2, 78.1, 62.0],
    })

    count = df.adbc.to_adbc(uri, "sys_metrics", mode="create")
    assert count == 3

    read_back = read_adbc(uri, "SELECT * FROM sys_metrics")
    assert len(read_back) == 3
