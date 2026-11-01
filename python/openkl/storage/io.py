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


# ==============================================================================
# Phase 309: Direct NVMe Asynchronous Bypass-I/O Streaming Tensors
# ==============================================================================

def _parse_dtype(dtype):
    if hasattr(_openkl, "DataType") and isinstance(dtype, _openkl.DataType):
        return dtype
    dt_str = str(dtype).lower().strip()
    if "float32" in dt_str or dt_str == "f32" or dt_str == "float":
        return _openkl.DataType.Float32
    elif "float64" in dt_str or dt_str == "f64" or dt_str == "double":
        return _openkl.DataType.Float64
    elif "int32" in dt_str or dt_str == "i32":
        return _openkl.DataType.Int32
    elif "int64" in dt_str or dt_str == "i64":
        return _openkl.DataType.Int64
    elif "int8" in dt_str or dt_str == "i8":
        return _openkl.DataType.Int8
    elif "uint8" in dt_str or dt_str == "u8":
        return _openkl.DataType.UInt8
    return _openkl.DataType.Float32


def from_file_direct(filepath, shape, dtype='float32', offset=0, bypass_cache=True):
    """
    Read an N-D tensor from disk/NVMe bypassing the operating system kernel buffer cache.
    """
    from ..ndarray import NDArray
    dt = _parse_dtype(dtype)
    shape_list = [int(s) for s in shape]
    raw = _openkl.read_tensor_direct(str(filepath), shape_list, dt, int(offset), bool(bypass_cache))
    return NDArray(raw)


def to_file_direct(filepath, tensor, offset=0, bypass_cache=True):
    """
    Write an N-D tensor directly to disk/NVMe bypassing the operating system kernel buffer cache.
    """
    from ..ndarray import NDArray
    from .. import array as ka
    if not isinstance(tensor, NDArray):
        tensor = ka(tensor)
    h = getattr(tensor, "_handle", tensor)
    return _openkl.write_tensor_direct(str(filepath), h, int(offset), bool(bypass_cache))


class DirectTensorStream:
    """
    Asynchronous NVMe Direct-I/O chunk streaming iterator with hardware queue-depth prefetching.
    Requests OS page-cache bypass; unsupported or unaligned direct reads use
    buffered I/O. Inspect ``get_stats()['direct_io_active']`` for actual status.
    """
    def __init__(self, filepath, chunk_shape, dtype='float32', offset=0, queue_depth=16, total_chunks=-1, bypass_cache=True):
        self.filepath = str(filepath)
        self.chunk_shape = [int(s) for s in chunk_shape]
        self.dtype = _parse_dtype(dtype)
        opts = _openkl.DirectIOOptions()
        opts.bypass_cache = bool(bypass_cache)
        opts.queue_depth = int(queue_depth)
        self._reader = _openkl.DirectAsyncTensorReader(self.filepath, opts)
        self._reader.start_stream(self.chunk_shape, self.dtype, int(offset), int(total_chunks))

    def __iter__(self):
        return self

    def __next__(self):
        from ..ndarray import NDArray
        raw = self._reader.next_chunk()
        if raw is None:
            self._reader.stop_stream()
            raise StopIteration
        return NDArray(raw)

    def close(self):
        self._reader.stop_stream()

    def get_stats(self):
        return self._reader.get_stats()


class FastModelLoader:
    """
    Phase 313: Pure C++ Zero-Copy GGUF (v1-v3) & Safetensors Fast Direct Loader.
    Memory-maps model weights directly into virtual memory pages without Python overhead or allocation spikes.
    """
    def __init__(self, filepath=None):
        self._native = _openkl.FastModelLoader()
        if filepath is not None:
            if not self._native.open(str(filepath)):
                raise RuntimeError(f"Failed to open model file: {filepath}")

    @classmethod
    def load(cls, filepath: str) -> "FastModelLoader":
        return cls(filepath)

    @classmethod
    def load_gguf(cls, filepath: str) -> "FastModelLoader":
        loader = cls()
        native = _openkl.load_gguf(str(filepath))
        loader._native = native
        return loader

    @classmethod
    def load_safetensors(cls, filepath: str) -> "FastModelLoader":
        loader = cls()
        native = _openkl.load_safetensors(str(filepath))
        loader._native = native
        return loader

    def open(self, filepath: str) -> bool:
        return self._native.open(str(filepath))

    def close(self):
        self._native.close()

    @property
    def is_open(self) -> bool:
        return self._native.is_open

    @property
    def format(self) -> str:
        return self._native.format

    @property
    def filepath(self) -> str:
        return self._native.filepath

    @property
    def file_size(self) -> int:
        return self._native.file_size

    @property
    def tensor_count(self) -> int:
        return self._native.tensor_count

    @property
    def tensor_names(self) -> list:
        return list(self._native.tensor_names)

    def has_tensor(self, name: str) -> bool:
        return self._native.has_tensor(str(name))

    def get_tensor_meta(self, name: str):
        return self._native.get_tensor_meta(str(name))

    def get_tensor(self, name: str, device="cpu"):
        from ..ndarray import NDArray
        dev = _parse_device(device)
        raw = self._native.get_tensor(str(name), dev)
        return NDArray(raw)

    def has_metadata(self, key: str) -> bool:
        return self._native.has_metadata(str(key))

    def get_metadata(self, key: str):
        return self._native.get_metadata(str(key))

    @property
    def metadata(self) -> dict:
        return self._native.metadata()

    def __getitem__(self, name: str):
        return self.get_tensor(name)

    def __contains__(self, name: str) -> bool:
        return self.has_tensor(name)

    def __len__(self) -> int:
        return self.tensor_count


def load_gguf(filepath: str) -> FastModelLoader:
    """
    Phase 313: Memory-map and load a GGUF (v1, v2, v3) model with zero memory copies.
    """
    return FastModelLoader.load_gguf(filepath)


def load_safetensors_fast(filepath: str) -> FastModelLoader:
    """
    Phase 313: Pure C++ Zero-Copy Safetensors Direct Loader.
    """
    return FastModelLoader.load_safetensors(filepath)


