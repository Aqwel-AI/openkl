"""
OpenKL Out-of-Core Spill-to-Disk Processing & Streaming Pipeline
Enables processing datasets larger than physical RAM via disk-backed chunking,
external merge sorting, partitioned hash joins, and streaming sinks.
"""

import os
from .. import _openkl
from ..core.dataframe import DataFrame

def read_spill(filepath, device="auto"):
    """
    Read an out-of-core OpenKL binary spill file (.okls) into a DataFrame.
    Deserializes 64-byte aligned columnar buffers at NVMe SSD throughput.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Spill file not found: {filepath}")
    from ..core.series import _parse_device
    dev = _parse_device(device)
    tbl = _openkl.read_table_spill(str(filepath), dev)
    return DataFrame(tbl, device=device)

def to_spill(df, filepath):
    """
    Write DataFrame directly to an out-of-core OpenKL binary spill file (.okls).
    """
    _openkl.write_table_spill(df._tbl, str(filepath))

def concat(dfs):
    """
    Concatenate multiple OpenKL DataFrames along the row axis (UNION ALL).
    """
    if not dfs:
        return DataFrame()
    if len(dfs) == 1:
        return dfs[0]
    tbls = [d._tbl for d in dfs]
    merged_tbl = _openkl.concat_tables(tbls)
    return DataFrame(merged_tbl, device=dfs[0].device)

def iter_csv_batches(filepath, batch_size=50000, delimiter=','):
    """
    Generator streaming chunked DataFrames from a CSV file with constant memory usage.
    """
    import pyarrow.csv as pv
    from .io import from_arrow
    with pv.open_csv(filepath, read_options=pv.ReadOptions(block_size=batch_size * 256)) as reader:
        for batch in reader:
            df = from_arrow(batch)
            yield df

def iter_parquet_batches(filepath, batch_size=50000):
    """
    Generator streaming chunked DataFrames from a Parquet file with constant memory usage.
    """
    import pyarrow.parquet as pq
    from .io import from_arrow
    parquet_file = pq.ParquetFile(filepath)
    for batch in parquet_file.iter_batches(batch_size=batch_size):
        df = from_arrow(batch)
        yield df
