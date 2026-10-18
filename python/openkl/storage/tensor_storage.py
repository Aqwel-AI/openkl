"""
OpenKL Track F: Scientific Storage & Enterprise I/O Acceleration
Phases 186, 188, 231–235
"""

from typing import Dict, List, Optional, Tuple, Union, Any
from .. import _openkl
from ..ndarray import NDArray

def _to_handle(arr: Any):
    if hasattr(arr, "_handle"):
        return arr._handle
    return arr

def _from_handle(handle):
    if handle is None:
        return None
    return NDArray(handle)

def _parse_dtype(dtype: Union[str, Any]) -> _openkl.DataType:
    if isinstance(dtype, _openkl.DataType):
        return dtype
    s = str(dtype).lower()
    if "float64" in s or s == "f8":
        return _openkl.DataType.Float64
    if "float32" in s or s == "f4":
        return _openkl.DataType.Float32
    if "float16" in s or s == "f2":
        return _openkl.DataType.Float16
    if "bfloat16" in s or "bf16" in s:
        return _openkl.DataType.BFloat16
    if "int64" in s or s == "i8":
        return _openkl.DataType.Int64
    if "int32" in s or s == "i4":
        return _openkl.DataType.Int32
    if "int16" in s or s == "i2":
        return _openkl.DataType.Int16
    if "int8" in s or s == "i1":
        return _openkl.DataType.Int8
    if "uint64" in s or s == "u8":
        return _openkl.DataType.UInt64
    if "uint32" in s or s == "u4":
        return _openkl.DataType.UInt32
    if "uint16" in s or s == "u2":
        return _openkl.DataType.UInt16
    if "uint8" in s or s == "u1":
        return _openkl.DataType.UInt8
    if "bool" in s:
        return _openkl.DataType.Bool
    return _openkl.DataType.Float32

# ==============================================================================
# Phase 186: Zero-Copy Scientific HDF5 Connector
# ==============================================================================

def save_h5(filepath: str, datasets: Dict[str, Any]) -> None:
    """Write compliant scientific HDF5 multi-dataset container file."""
    c_map = {}
    for k, v in datasets.items():
        c_map[k] = _to_handle(v)
    _openkl.hdf5_write(filepath, c_map)

def inspect_h5(filepath: str) -> List[Dict[str, Any]]:
    """Inspect dataset metadata stored inside an HDF5 container."""
    infos = _openkl.hdf5_inspect(filepath)
    res = []
    for info in infos:
        res.append({
            "path": info.path,
            "shape": tuple(info.shape),
            "dtype": str(info.dtype),
            "data_offset": info.data_offset,
            "data_bytes": info.data_bytes
        })
    return res

def load_h5(filepath: str, dataset_name: str) -> NDArray:
    """Load an HDF5 dataset directly with zero-copy mmap."""
    h = _openkl.hdf5_read(filepath, dataset_name)
    return _from_handle(h)

def load_h5_slice(filepath: str, dataset_name: str, row_start: int, row_end: int) -> NDArray:
    """Hyperslab slicing: read a contiguous subset of rows without reading the entire dataset."""
    h = _openkl.hdf5_read_slice(filepath, dataset_name, row_start, row_end)
    return _from_handle(h)

# ==============================================================================
# Phase 188: SIMD Zstandard-Compressed Tensor Archives
# ==============================================================================

def save_zstd(filepath: str, arr: Any, compression_level: int = 3, byte_shuffle: bool = True) -> None:
    """Save array to SIMD Zstandard-compressed tensor archive (.zst_arr / .knpzstd)."""
    _openkl.zstd_save(filepath, _to_handle(arr), compression_level, byte_shuffle)

def load_zstd(filepath: str) -> NDArray:
    """Load array from SIMD Zstandard-compressed tensor archive."""
    h = _openkl.zstd_load(filepath)
    return _from_handle(h)

def inspect_zstd(filepath: str) -> Dict[str, Any]:
    """Inspect metadata header of compressed tensor archive without decompressing payload."""
    info = _openkl.zstd_inspect(filepath)
    return {
        "shape": tuple(info.shape),
        "dtype": str(info.dtype),
        "uncompressed_bytes": info.uncompressed_bytes,
        "compressed_bytes": info.compressed_bytes,
        "byte_shuffled": info.byte_shuffled,
        "block_size": info.block_size,
        "compression_ratio": (info.uncompressed_bytes / max(1, info.compressed_bytes))
    }

def compress_zstd_bytes(arr: Any, compression_level: int = 3, byte_shuffle: bool = True) -> bytes:
    """In-memory SIMD Zstandard compression of an array."""
    return _openkl.zstd_compress_bytes(_to_handle(arr), compression_level, byte_shuffle)

def decompress_zstd_bytes(data: bytes) -> NDArray:
    """In-memory decompression of SIMD Zstandard compressed array bytes."""
    h = _openkl.zstd_decompress_bytes(data)
    return _from_handle(h)

# ==============================================================================
# Phase 231: Cloud Storage Direct Streaming Tensor I/O
# ==============================================================================

def cloud_save_tensor(uri: str, arr: Any, chunk_size: int = 4 * 1024 * 1024) -> None:
    """Stream NDArray to remote object storage (s3://, gs://, gcs://, mock://)."""
    _openkl.cloud_upload_tensor(uri, _to_handle(arr), chunk_size)

def cloud_inspect_tensor(uri: str) -> Dict[str, Any]:
    """Inspect remote cloud tensor metadata with a single small byte-range request."""
    meta = _openkl.cloud_inspect_tensor(uri)
    return {
        "shape": tuple(meta.shape),
        "dtype": str(meta.dtype),
        "data_offset": meta.data_offset,
        "total_bytes": meta.total_bytes
    }

def cloud_load_tensor(uri: str) -> NDArray:
    """Download entire tensor from remote cloud object storage."""
    h = _openkl.cloud_download_tensor(uri)
    return _from_handle(h)

def cloud_load_tensor_slice(uri: str, row_start: int, row_end: int) -> NDArray:
    """Stream remote hyperslab slice directly via HTTP/2 byte range requests."""
    h = _openkl.cloud_download_tensor_slice(uri, row_start, row_end)
    return _from_handle(h)

def cloud_tensor_stats() -> Dict[str, Any]:
    """Retrieve telemetry metrics for remote cloud tensor requests."""
    return _openkl.cloud_tensor_stats()

def cloud_tensor_reset_stats() -> None:
    """Reset telemetry metrics for cloud tensor requests."""
    _openkl.cloud_tensor_reset_stats()

# ==============================================================================
# Phase 232: High-Performance Memory-Mapped Disk Array (mmap_array)
# ==============================================================================

class MMapArray:
    """Out-of-core memory-mapped disk array backed by OS virtual memory."""

    def __init__(self, filepath: str, shape: Tuple[int, ...], dtype: str = "float32", mode: str = "r+"):
        dt = _parse_dtype(dtype)
        if mode in ("w+", "w"):
            self._c_mmap = _openkl.MMapArray.create(filepath, list(shape), dt, "w+")
        else:
            self._c_mmap = _openkl.MMapArray.open(filepath, list(shape), dt, mode)
        self._filepath = filepath
        self._shape = tuple(self._c_mmap.shape)
        self._dtype = dtype

    @property
    def filepath(self) -> str:
        return self._c_mmap.filepath

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(self._c_mmap.shape)

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def size(self) -> int:
        s = 1
        for d in self._shape:
            s *= d
        return s

    @property
    def size_bytes(self) -> int:
        return self._c_mmap.size_bytes

    @property
    def is_open(self) -> bool:
        return self._c_mmap.is_open

    def as_ndarray(self) -> NDArray:
        """Zero-copy NDArray view wrapping the memory-mapped file buffer."""
        h = self._c_mmap.as_ndarray()
        return _from_handle(h)

    def sync(self, async_mode: bool = False) -> None:
        """Flush dirty pages to disk via msync."""
        self._c_mmap.sync(async_mode)

    def prefetch(self, offset_bytes: int = 0, length_bytes: int = 0) -> None:
        """Issue kernel page prefetch advice (madvise MADV_WILLNEED)."""
        self._c_mmap.prefetch(offset_bytes, length_bytes)

    def dontneed(self, offset_bytes: int = 0, length_bytes: int = 0) -> None:
        """Advise kernel to release cached pages from physical memory (MADV_DONTNEED)."""
        self._c_mmap.dontneed(offset_bytes, length_bytes)

    def close(self) -> None:
        """Sync and unmap memory-mapped region."""
        self._c_mmap.close()

    def __getitem__(self, key) -> Any:
        return self.as_ndarray()[key]

    def __setitem__(self, key, val) -> None:
        self.as_ndarray()[key] = val

    def __repr__(self) -> str:
        return f"MMapArray(filepath='{self.filepath}', shape={self.shape}, dtype={self._dtype})"

def mmap_array(filepath: str, dtype: str = "float32", mode: str = "r+", shape: Optional[Tuple[int, ...]] = None) -> MMapArray:
    """Drop-in numpy.memmap replacement for out-of-core array computing."""
    if shape is None:
        raise ValueError("shape parameter is required for mmap_array")
    return MMapArray(filepath=filepath, shape=shape, dtype=dtype, mode=mode)

# ==============================================================================
# Phase 233: Apache Arrow Tensor IPC Stream Bridge
# ==============================================================================

def to_arrow_ipc(arr: Any, dim_names: Optional[List[str]] = None) -> bytes:
    """Serialize NDArray to Apache Arrow Tensor IPC stream bytes."""
    names = dim_names or []
    return _openkl.arrow_to_ipc_bytes(_to_handle(arr), names)

def to_arrow_ipc_file(filepath: str, arr: Any, dim_names: Optional[List[str]] = None) -> None:
    """Save NDArray to Apache Arrow Tensor IPC file."""
    names = dim_names or []
    _openkl.arrow_to_ipc_file(filepath, _to_handle(arr), names)

def from_arrow_ipc(data: bytes) -> NDArray:
    """Deserialize Apache Arrow Tensor IPC bytes to NDArray."""
    h = _openkl.arrow_from_ipc_bytes(data)
    return _from_handle(h)

def from_arrow_ipc_file(filepath: str) -> NDArray:
    """Load NDArray from Apache Arrow Tensor IPC file."""
    h = _openkl.arrow_from_ipc_file(filepath)
    return _from_handle(h)

def inspect_arrow_ipc(data: bytes) -> Dict[str, Any]:
    """Inspect Arrow Tensor IPC metadata."""
    meta = _openkl.arrow_inspect_ipc_bytes(data)
    return {
        "shape": tuple(meta.shape),
        "strides": tuple(meta.strides),
        "dim_names": list(meta.dim_names),
        "dtype": str(meta.dtype),
        "body_bytes": meta.body_bytes
    }

def to_arrow_tensor(arr: Any, dim_names: Optional[List[str]] = None):
    """
    Convert NDArray to pyarrow.Tensor if pyarrow is installed;
    otherwise return serialized Arrow IPC bytes.
    """
    try:
        import pyarrow as pa
        np_arr = arr.to_numpy() if hasattr(arr, "to_numpy") else arr
        return pa.Tensor.from_numpy(np_arr, dim_names=dim_names)
    except Exception:
        return to_arrow_ipc(arr, dim_names)

def from_arrow_tensor(arrow_obj: Any) -> NDArray:
    """Convert pyarrow.Tensor or Arrow IPC bytes to OpenKL NDArray."""
    if isinstance(arrow_obj, (bytes, bytearray)):
        return from_arrow_ipc(bytes(arrow_obj))
    try:
        import pyarrow as pa
        if isinstance(arrow_obj, pa.Tensor):
            from ..numpy import array
            return array(arrow_obj.to_numpy())
    except Exception:
        pass
    raise TypeError(f"Unsupported Arrow object type: {type(arrow_obj)}")

# ==============================================================================
# Phase 234: Parquet Multi-Dimensional Tensor Column I/O
# ==============================================================================

def save_parquet_tensors(filepath: str, tensors: Dict[str, Any]) -> None:
    """Write multi-dimensional NDArrays as named tensor columns in a Parquet file."""
    c_map = {}
    for k, v in tensors.items():
        c_map[k] = _to_handle(v)
    _openkl.parquet_write_tensors(filepath, c_map)

def load_parquet_tensor(filepath: str, tensor_name: str) -> NDArray:
    """Read multi-dimensional tensor column by name from a Parquet file."""
    h = _openkl.parquet_read_tensor(filepath, tensor_name)
    return _from_handle(h)

def inspect_parquet_tensors(filepath: str) -> List[Dict[str, Any]]:
    """Inspect tensor columns and dimensions embedded in a Parquet file."""
    infos = _openkl.parquet_inspect_tensors(filepath)
    res = []
    for info in infos:
        res.append({
            "name": info.name,
            "shape": tuple(info.shape),
            "dtype": str(info.dtype),
            "offset": info.offset,
            "bytes": info.bytes
        })
    return res

# ==============================================================================
# Phase 235: Shared-Memory Tensor Ring-Buffer for IPC (< 200 ns)
# ==============================================================================

class SharedTensorRingBuffer:
    """Lock-free atomic circular shared memory tensor ring buffer."""

    def __init__(self, c_ring):
        self._c_ring = c_ring

    @classmethod
    def create(cls, name: str, shape: Tuple[int, ...], dtype: str = "float32", capacity: int = 4):
        dt = _parse_dtype(dtype)
        c_ring = _openkl.SharedTensorRingBuffer.create(name, list(shape), dt, capacity)
        return cls(c_ring)

    @classmethod
    def attach(cls, name: str):
        c_ring = _openkl.SharedTensorRingBuffer.attach(name)
        return cls(c_ring)

    @property
    def name(self) -> str:
        return self._c_ring.name

    @property
    def is_owner(self) -> bool:
        return self._c_ring.is_owner

    @property
    def capacity(self) -> int:
        return self._c_ring.capacity

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(self._c_ring.shape)

    @property
    def slot_bytes(self) -> int:
        return self._c_ring.slot_bytes

    @property
    def write_count(self) -> int:
        return self._c_ring.write_count

    @property
    def read_count(self) -> int:
        return self._c_ring.read_count

    def write(self, arr: Any, block: bool = True, timeout_ms: int = 1000) -> bool:
        """Write array into next available shared memory slot."""
        return self._c_ring.write_tensor(_to_handle(arr), block, timeout_ms)

    def read(self, block: bool = True, timeout_ms: int = 1000) -> Optional[NDArray]:
        """Read array from next ready shared memory slot."""
        h = self._c_ring.read_tensor(block, timeout_ms)
        return _from_handle(h)

    def close(self) -> None:
        """Unmap and cleanup shared memory segment."""
        self._c_ring.close()

    def __repr__(self) -> str:
        return f"SharedTensorRingBuffer(name='{self.name}', shape={self.shape}, capacity={self.capacity}, is_owner={self.is_owner})"

def create_shared_tensor_ring(name: str, shape: Tuple[int, ...], dtype: str = "float32", capacity: int = 4) -> SharedTensorRingBuffer:
    """Create a new POSIX shared memory circular tensor ring buffer."""
    return SharedTensorRingBuffer.create(name, shape, dtype, capacity)

def attach_shared_tensor_ring(name: str) -> SharedTensorRingBuffer:
    """Attach to an existing POSIX shared memory tensor ring buffer."""
    return SharedTensorRingBuffer.attach(name)
