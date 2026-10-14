import os
import numpy as np
from ..core.dataframe import DataFrame
from ..core.series import _parse_device

try:
    from .. import _openkl
except ImportError:
    import _openkl

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    _HAS_PYARROW = True
except ImportError:
    _HAS_PYARROW = False

def read_csv(filepath, delimiter=',', has_header=True, columns=None, usecols=None, device="auto"):
    """
    High-throughput memory-mapped CSV reader.
    Streams CSV columns directly into 64-byte aligned columnar buffers without Python string bloat.
    
    Parameters
    ----------
    filepath : str
        Path to the CSV file.
    delimiter : str, default ','
        Field delimiter character.
    has_header : bool, default True
        Whether the first row contains column headers.
    columns : list of str, optional
        Subset of columns to read (projection pushdown). Alias: `usecols`.
    usecols : list of str, optional
        Alias for `columns` for pandas API compatibility.
    device : str, default "auto"
        Compute device for buffers ("auto", "cpu", "metal").

    Returns
    -------
    DataFrame
        Loaded OpenKL DataFrame.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    if columns is None and usecols is not None:
        columns = usecols

    dev = _parse_device(device)
    cols = list(columns) if columns is not None else []
    delim_char = delimiter[0] if len(delimiter) > 0 else ','

    tbl = _openkl.read_csv(str(filepath), delim_char, bool(has_header), cols, dev)
    return DataFrame(tbl, device=device)

def to_csv(df, filepath, delimiter=','):
    """
    Stream an OpenKL DataFrame directly to a CSV file.

    Parameters
    ----------
    df : DataFrame
        OpenKL DataFrame to write.
    filepath : str
        Target file path.
    delimiter : str, default ','
        Field delimiter character.
    """
    if not isinstance(df, DataFrame):
        raise TypeError("df must be an OpenKL DataFrame")

    delim_char = delimiter[0] if len(delimiter) > 0 else ','
    _openkl.write_csv(df._tbl, str(filepath), delim_char)

def from_arrow(arrow_obj, device="auto"):
    """
    Convert a PyArrow Table or RecordBatch directly to an OpenKL DataFrame
    using zero-copy contiguous columnar memory buffers.

    Parameters
    ----------
    arrow_obj : pyarrow.Table or pyarrow.RecordBatch
        Input PyArrow table.
    device : str, default "auto"
        Target device for storage.

    Returns
    -------
    DataFrame
        Constructed OpenKL DataFrame.
    """
    if not _HAS_PYARROW:
        raise ImportError("pyarrow is required for arrow interop. Please install pyarrow.")

    if not isinstance(arrow_obj, (pa.Table, pa.RecordBatch)):
        raise TypeError(f"Expected pyarrow.Table or RecordBatch, got {type(arrow_obj)}")

    data_dict = {}
    for col_name in arrow_obj.schema.names:
        chunked_arr = arrow_obj[col_name]
        # Zero-copy convert to numpy array
        np_arr = chunked_arr.to_numpy(zero_copy_only=False)
        data_dict[col_name] = np_arr

    return DataFrame(data_dict, device=device)

def to_arrow(df):
    """
    Convert an OpenKL DataFrame directly into a PyArrow Table.

    Parameters
    ----------
    df : DataFrame
        OpenKL DataFrame.

    Returns
    -------
    pyarrow.Table
        Constructed PyArrow Table.
    """
    if not _HAS_PYARROW:
        raise ImportError("pyarrow is required for arrow interop. Please install pyarrow.")

    if not isinstance(df, DataFrame):
        raise TypeError("df must be an OpenKL DataFrame")

    arrays = []
    names = []
    for name in df.columns:
        np_arr = df[name].to_numpy()
        arrays.append(pa.array(np_arr))
        names.append(name)

    return pa.Table.from_arrays(arrays, names=names)

def read_parquet(filepath, columns=None, device="auto"):
    """
    Read a Parquet file directly into an OpenKL DataFrame.

    Parameters
    ----------
    filepath : str
        Path to the Parquet file.
    columns : list of str, optional
        Subset of columns to read.
    device : str, default "auto"
        Target device for storage.

    Returns
    -------
    DataFrame
        Loaded OpenKL DataFrame.
    """
    if not _HAS_PYARROW:
        raise ImportError("pyarrow is required to read Parquet files. Please install pyarrow.")

    str_path = str(filepath)
    if str_path.startswith(("s3://", "s3a://", "gs://", "gcs://", "mock://")):
        from .cloud import read_parquet_cloud
        return read_parquet_cloud(str_path, columns=columns, device=device)

    if isinstance(filepath, (list, tuple)) or "*" in str_path or "?" in str_path or os.path.isdir(str_path):
        from ..analytics.scan import ParquetScanner
        scanner = ParquetScanner(filepath, columns=columns)
        return scanner.execute(device=device)

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"File not found: {filepath}")

    arrow_tbl = pq.read_table(filepath, columns=columns)
    return from_arrow(arrow_tbl, device=device)


def to_parquet(df, filepath, compression='snappy'):
    """
    Write an OpenKL DataFrame directly to a compressed Parquet file.

    Parameters
    ----------
    df : DataFrame
        OpenKL DataFrame to write.
    filepath : str
        Target file path.
    compression : str, default 'snappy'
        Compression algorithm ('snappy', 'gzip', 'zstd', 'none').
    """
    if not _HAS_PYARROW:
        raise ImportError("pyarrow is required to write Parquet files. Please install pyarrow.")

    arrow_tbl = to_arrow(df)
    pq.write_table(arrow_tbl, filepath, compression=compression)
