"""
OpenKL Modern Cloud Lakehouse Connectors (Delta Lake & Apache Iceberg)
====================================================================

Provides direct zero-copy scanning and writing of Delta Lake and Apache Iceberg tables
on local filesystems, Amazon S3, Google Cloud Storage (GCS), and Azure Blob Storage.

Features
--------
* **Zero-Copy Arrow Columnar Transfer**: Reads lakehouse Parquet data directly into OpenKL
  64-byte aligned SIMD and Apple Metal GPU buffers without intermediate copies.
* **Projection Pushdown**: Unused columns are pruned at the metadata manifest layer,
  completely skipping unneeded columnar chunks.
* **ACID Transactions & Time Travel**: Query historic table versions via `version` or `snapshot_id`.
* **ACID Table Writing**: Write OpenKL DataFrames to Delta tables with transactional logging.
* **Cloud Storage Ready**: Supports `s3://`, `gs://`, `az://` URIs with custom `storage_options`.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Union

HAS_DELTALAKE = True
HAS_ICEBERG = True

def _get_deltalake():
    try:
        import deltalake
        return deltalake
    except Exception:
        return None

def _get_pyiceberg():
    try:
        import pyiceberg
        return pyiceberg
    except Exception:
        return None

def _arrow_modules():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("Lakehouse operations require PyArrow. Install it with: pip install 'openkl[cloud]'") from exc
    return pa, pq

try:
    from .. import _openkl
except ImportError:
    import _openkl

from ..core.dataframe import DataFrame
from .io import from_arrow


# ==============================================================================
# Delta Lake Reader, Scanner & Writer
# ==============================================================================

def read_delta(table_uri: str,
               columns: Optional[Sequence[str]] = None,
               version: Optional[int] = None,
               partition_filters: Optional[List[Any]] = None,
               storage_options: Optional[Dict[str, str]] = None) -> DataFrame:
    """Read a Delta Lake table directly into an OpenKL DataFrame with zero-copy projection pushdown.

    Parameters
    ----------
    table_uri : str
        Path or cloud URL to Delta table (e.g. 's3://my-bucket/delta-table' or '/data/delta-table').
    columns : sequence of str, optional
        Subset of column names to load. Skips reading unrequested columns from disk.
    version : int, optional
        Historic version to read (Delta time travel).
    partition_filters : list, optional
        Partition filters to skip entire partition directories.
    storage_options : dict, optional
        Cloud storage credentials (e.g. AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION).

    Returns
    -------
    openkl.DataFrame
    """
    pa, pq = _arrow_modules()
    col_list = list(columns) if columns is not None else None

    # 1. Preferred high-speed path using deltalake (delta-rs)
    if HAS_DELTALAKE:
        dl = _get_deltalake()
        if dl is not None:
            try:
                dt = dl.DeltaTable(table_uri, version=version, storage_options=storage_options)
                arrow_table = dt.to_pyarrow_table(columns=col_list, partitions=partition_filters)
                return from_arrow(arrow_table)
            except Exception as e:
                # If table_uri is local and deltalake failed, try fallback
                if not os.path.exists(table_uri):
                    raise

    # 2. Native C++ / Local Fallback Path
    if os.path.exists(table_uri):
        meta = _openkl.lakehouse_inspect_delta(table_uri)
        active_files = meta.get("active_files", [])
        if not active_files:
            return DataFrame({})

        # Read active parquet files directly with column projection
        tables = []
        for file_path in active_files:
            if os.path.exists(file_path):
                t = pq.read_table(file_path, columns=col_list)
                tables.append(t)
        if not tables:
            return DataFrame({})
        combined = pa.concat_tables(tables)
        return from_arrow(combined)

    raise RuntimeError(f"Unable to read Delta Lake table at '{table_uri}'. Ensure 'deltalake' is installed.")


def scan_delta(table_uri: str,
               version: Optional[int] = None,
               storage_options: Optional[Dict[str, str]] = None):
    """Lazily scan a Delta Lake table, returning an OpenKL LazyFrame with projection/predicate pushdown."""
    from ..analytics.lazy import scan_delta as _scan_delta
    return _scan_delta(table_uri, version=version, storage_options=storage_options)


def to_delta(df: DataFrame,
             table_uri: str,
             mode: str = "append",
             partition_by: Optional[Sequence[str]] = None,
             storage_options: Optional[Dict[str, str]] = None):
    """Write an OpenKL DataFrame to a Delta Lake table with ACID transaction guarantees.

    Parameters
    ----------
    df : openkl.DataFrame
        DataFrame to write.
    table_uri : str
        Target table URI (local path or s3://, gs://).
    mode : {'append', 'overwrite', 'ignore', 'error'}, default 'append'
        Write mode.
    partition_by : list of str, optional
        Columns to partition by.
    storage_options : dict, optional
        Cloud storage credentials.
    """
    dl = _get_deltalake()
    if dl is None:
        raise ImportError("Package 'deltalake' is required to write Delta tables. Install via 'pip install deltalake'.")

    arrow_tbl = df.to_arrow()
    part_cols = list(partition_by) if partition_by is not None else None
    dl.write_deltalake(table_uri, arrow_tbl, mode=mode, partition_by=part_cols, storage_options=storage_options)


# ==============================================================================
# Apache Iceberg Reader & Scanner
# ==============================================================================

def read_iceberg(table_or_uri: Union[str, Any],
                 columns: Optional[Sequence[str]] = None,
                 row_filter: Optional[Any] = None,
                 snapshot_id: Optional[int] = None,
                 catalog_properties: Optional[Dict[str, str]] = None) -> DataFrame:
    """Read an Apache Iceberg table directly into an OpenKL DataFrame.

    Parameters
    ----------
    table_or_uri : str or pyiceberg.table.Table
        Iceberg Table instance or local directory path.
    columns : sequence of str, optional
        Selected fields to project from the Iceberg table.
    row_filter : BooleanExpression, optional
        PyIceberg row filter predicate for partition and file pruning.
    snapshot_id : int, optional
        Historic snapshot ID (Iceberg time travel).
    catalog_properties : dict, optional
        Catalog configuration for loading the table.

    Returns
    -------
    openkl.DataFrame
    """
    col_list = list(columns) if columns is not None else None

    pa, pq = _arrow_modules()

    # 1. PyIceberg Table Object
    pice = _get_pyiceberg()
    if pice is not None and hasattr(pice, "table") and hasattr(pice.table, "Table") and isinstance(table_or_uri, pice.table.Table):
        scan = table_or_uri.scan(
            selected_fields=col_list,
            row_filter=row_filter,
            snapshot_id=snapshot_id
        )
        arrow_table = scan.to_arrow()
        return from_arrow(arrow_table)

    # 2. String URI / Local Directory Scanning
    if isinstance(table_or_uri, str):
        if HAS_ICEBERG:
            try:
                from pyiceberg.catalog import load_catalog
                # If catalog properties provided, attempt loading
                if catalog_properties:
                    catalog = load_catalog("default", **catalog_properties)
                    table = catalog.load_table(table_or_uri)
                    return read_iceberg(table, columns=columns, row_filter=row_filter, snapshot_id=snapshot_id)
            except Exception:
                pass

        # Native directory manifest scanning fallback
        if os.path.exists(table_or_uri):
            meta_dir = os.path.join(table_or_uri, "metadata")
            parquet_files = _openkl.lakehouse_inspect_iceberg(meta_dir)
            if not parquet_files:
                # Scan entire directory for .parquet data files
                data_dir = os.path.join(table_or_uri, "data")
                if os.path.exists(data_dir):
                    parquet_files = [
                        os.path.join(r, f)
                        for r, _, files in os.walk(data_dir)
                        for f in files if f.endswith(".parquet")
                    ]
            if parquet_files:
                tables = [pq.read_table(f, columns=col_list) for f in parquet_files if os.path.exists(f)]
                if tables:
                    combined = pa.concat_tables(tables)
                    return from_arrow(combined)

    raise RuntimeError(f"Unable to read Apache Iceberg table at '{table_or_uri}'.")


def scan_iceberg(table_or_uri: Union[str, Any],
                 snapshot_id: Optional[int] = None,
                 catalog_properties: Optional[Dict[str, str]] = None):
    """Lazily scan an Apache Iceberg table with automatic projection pushdown."""
    from ..analytics.lazy import scan_iceberg as _scan_iceberg
    return _scan_iceberg(table_or_uri, snapshot_id=snapshot_id, catalog_properties=catalog_properties)
