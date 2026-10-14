"""
OpenKL Zero-Copy Arrow Database Connectivity (ADBC) Engine (openkl.adbc).

High-throughput, zero-copy native database exchange supporting PostgreSQL, DuckDB,
SQLite, and high-speed in-memory Arrow RecordBatch streaming.
"""

from typing import List, Optional, Union, Any
import os
from .. import _openkl

# Re-export C++ primitives
AdbcDriverType = _openkl.AdbcDriverType
AdbcIngestMode = _openkl.AdbcIngestMode
AdbcTableStats = _openkl.AdbcTableStats
AdbcRecordBatchReader = _openkl.AdbcRecordBatchReader
AdbcConnection = _openkl.AdbcConnection


def connect(uri: str, batch_size: int = 65536) -> AdbcConnection:
    """Establish an ADBC connection to a database URI."""
    return _openkl.adbc_connect(uri, batch_size)


connect_adbc = connect


def read_adbc(uri: str, query: str, batch_size: int = 65536):
    """Execute a query via ADBC and return results as an OpenKL DataFrame."""
    # Special handling for SQLite files on disk if not already registered in C++ memory
    if uri.startswith("sqlite:///") or uri.startswith("sqlite:"):
        db_path = uri.replace("sqlite:///", "").replace("sqlite:", "")
        if os.path.exists(db_path):
            import sqlite3
            import pyarrow as pa
            from .io import from_arrow
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            cursor.execute(query)
            cols = [desc[0] for desc in cursor.description] if cursor.description else []
            rows = cursor.fetchall()
            conn.close()

            if not rows:
                from ..core.dataframe import DataFrame
                return DataFrame({col: [] for col in cols})

            # Convert to PyArrow Table then to OpenKL
            col_data = {col: [row[i] for row in rows] for i, col in enumerate(cols)}
            pa_table = pa.Table.from_pydict(col_data)
            return from_arrow(pa_table)

    tbl = _openkl.adbc_read(uri, query, batch_size)
    from ..core.dataframe import DataFrame
    return DataFrame(tbl)


def to_adbc(df, uri: str, table_name: str, mode: str = "create") -> int:
    """Export an OpenKL DataFrame to an ADBC destination table."""
    # Special handling for SQLite files on disk
    if uri.startswith("sqlite:///") or uri.startswith("sqlite:"):
        db_path = uri.replace("sqlite:///", "").replace("sqlite:", "")
        import sqlite3
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()

        if mode == "replace":
            cur.execute(f"DROP TABLE IF EXISTS {table_name}")

        cols = df.columns
        col_defs = []
        for c in cols:
            col_defs.append(f'"{c}" TEXT')
        cur.execute(f"CREATE TABLE IF NOT EXISTS {table_name} ({', '.join(col_defs)})")

        placeholders = ", ".join(["?"] * len(cols))
        rows = []
        for i in range(len(df)):
            row = [str(df[c].iloc[i]) for c in cols]
            rows.append(row)

        cur.executemany(f"INSERT INTO {table_name} VALUES ({placeholders})", rows)
        conn.commit()
        conn.close()

    # Also register in native C++ ADBC pool
    return _openkl.adbc_write(uri, table_name, df._tbl, mode)


class ADBCAccessor:
    """DataFrame accessor for ADBC database operations (`df.adbc`)."""

    def __init__(self, df):
        self._df = df

    def to_adbc(self, uri: str, table_name: str, mode: str = "create") -> int:
        """Export this DataFrame to an ADBC destination."""
        return to_adbc(self._df, uri, table_name, mode)
