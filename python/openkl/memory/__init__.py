"""
OpenKL Memory Management & Resilience Subsystem
 Transparent Memory Tiering & Automatic NVMe OOM Paging
"""

from typing import Union, Tuple, Optional, Dict, Any
import numpy as np

try:
    from .. import _openkl
except ImportError:
    import _openkl


class AllocationBudget:
    """Limit new owned OpenKL buffers on this thread, in aligned bytes.

    Counters include surviving allocations across sequential entries.
    Nested scopes charge every active budget. Excludes external storage,
    temporary workspaces and allocations made on other threads.
    """

    def __init__(self, limit_bytes: int):
        from numbers import Integral
        if isinstance(limit_bytes, bool) or not isinstance(limit_bytes, Integral) or limit_bytes <= 0:
            raise ValueError("limit_bytes must be a positive integer")
        self._budget = _openkl._AllocationBudget(int(limit_bytes))

    def __enter__(self) -> "AllocationBudget":
        self._budget.enter()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self._budget.leave()

    @property
    def limit_bytes(self) -> int:
        return self._budget.limit_bytes

    @property
    def live_bytes(self) -> int:
        return self._budget.live_bytes

    @property
    def peak_bytes(self) -> int:
        return self._budget.peak_bytes

    @property
    def rejections(self) -> int:
        return self._budget.rejections


def set_memory_limit(
    limit: Union[str, int],
    auto_spill: bool = True,
    spill_path: str = "/tmp/openkl_tier",
    watermark_ratio: float = 0.90
) -> None:
    """
    Set transparent memory tiering RAM limit and auto-paging policy.
    
    Parameters
    ----------
    limit : str or int
        RAM limit string (e.g. "16GB", "512MB", "1TB") or integer bytes.
    auto_spill : bool, default True
        When True, automatically evacuates LRU pages to NVMe backing store on OOM.
    spill_path : str, default "/tmp/openkl_tier"
        Directory path for spilled NVMe backing pages.
    watermark_ratio : float, default 0.90
        Memory watermark threshold (0.0 to 1.0) triggering background LRU eviction.
    """
    manager = _openkl.SelfHealingTierManager.instance()
    if isinstance(limit, str):
        limit_bytes = _openkl.SelfHealingTierManager.parse_memory_string(limit)
    else:
        limit_bytes = int(limit)

    manager.configure(limit_bytes, auto_spill, spill_path, watermark_ratio)


def get_memory_stats() -> Dict[str, Any]:
    """
    Retrieve current memory tiering statistics.
    """
    manager = _openkl.SelfHealingTierManager.instance()
    stats = manager.get_stats()
    return {
        "ram_limit_bytes": stats.ram_limit_bytes,
        "current_ram_bytes": stats.current_ram_bytes,
        "current_nvme_bytes": stats.current_nvme_bytes,
        "total_virtual_bytes": stats.total_virtual_bytes,
        "page_faults": stats.page_faults,
        "evictions": stats.evictions,
        "watermark_ratio": stats.watermark_ratio,
        "auto_spill": stats.auto_spill,
        "spill_path": stats.spill_path
    }


def reset_memory_tier() -> None:
    """
    Reset memory tier manager state, releasing all active tiered allocations.
    """
    manager = _openkl.SelfHealingTierManager.instance()
    manager.reset()


class TieredArray:
    """
    Transparent virtual N-D array backed by tiered memory (RAM + NVMe paging).
    """
    def __init__(
        self,
        shape: Union[int, Tuple[int, ...]],
        dtype: str = "float32",
        page_size_mb: int = 2,
        name_hint: str = ""
    ):
        if isinstance(shape, int):
            self._shape = (shape,)
        else:
            self._shape = tuple(shape)

        self._dtype_str = str(dtype).lower()
        if "32" in self._dtype_str or self._dtype_str == "float":
            self._itemsize = 4
            self._dtype_enum = _openkl.DataType.Float32
            self._np_dtype = np.float32
        elif "64" in self._dtype_str or self._dtype_str == "double":
            self._itemsize = 8
            self._dtype_enum = _openkl.DataType.Float64
            self._np_dtype = np.float64
        elif "int32" in self._dtype_str:
            self._itemsize = 4
            self._dtype_enum = _openkl.DataType.Int32
            self._np_dtype = np.int32
        else:
            self._itemsize = 4
            self._dtype_enum = _openkl.DataType.Float32
            self._np_dtype = np.float32

        num_elements = int(np.prod(self._shape))
        self._size = num_elements
        self._nbytes = num_elements * self._itemsize

        page_size_bytes = max(page_size_mb, 1) * 1024 * 1024
        manager = _openkl.SelfHealingTierManager.instance()
        self._buf = manager.allocate_tiered(self._nbytes, page_size_bytes, name_hint)

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._shape

    @property
    def size(self) -> int:
        return self._size

    @property
    def nbytes(self) -> int:
        return self._nbytes

    @property
    def dtype(self) -> str:
        return self._dtype_str

    @property
    def num_pages(self) -> int:
        return self._buf.num_pages

    @property
    def page_size(self) -> int:
        return self._buf.page_size

    def fill(self, value: float) -> None:
        """Fill array elements with a constant value."""
        if self._itemsize == 4:
            self._buf.fill_float32(float(value), self._size)
        else:
            # Slower path for float64
            for i in range(self._size):
                self._buf.set_float64(i, float(value))

    def sum(self) -> float:
        """Compute sum of elements via out-of-core streaming page reduction."""
        return _openkl.tiered_reduce_sum(self._buf, self._dtype_enum, self._size)

    def __getitem__(self, idx: int) -> float:
        if idx < 0:
            idx += self._size
        if idx < 0 or idx >= self._size:
            raise IndexError("Index out of range")
        if self._itemsize == 4:
            return self._buf.get_float32(idx)
        else:
            return self._buf.get_float64(idx)

    def __setitem__(self, idx: int, value: float) -> None:
        if idx < 0:
            idx += self._size
        if idx < 0 or idx >= self._size:
            raise IndexError("Index out of range")
        if self._itemsize == 4:
            self._buf.set_float32(idx, float(value))
        else:
            self._buf.set_float64(idx, float(value))

    def __add__(self, other: 'TieredArray') -> 'TieredArray':
        if not isinstance(other, TieredArray):
            raise TypeError("Addition currently supported only between TieredArray instances")
        if self._shape != other._shape:
            raise ValueError(f"Shape mismatch: {self._shape} vs {other._shape}")

        out = TieredArray(self._shape, dtype=self._dtype_str, page_size_mb=self._buf.page_size // (1024 * 1024))
        _openkl.tiered_elementwise_add(self._buf, other._buf, out._buf, self._dtype_enum, self._size)
        return out

    def matmul(self, other: 'TieredArray') -> 'TieredArray':
        """Tiled out-of-core matrix multiplication."""
        if len(self._shape) != 2 or len(other._shape) != 2:
            raise ValueError("matmul requires 2D matrices")
        M, K = self._shape
        K2, N = other._shape
        if K != K2:
            raise ValueError(f"Inner dimension mismatch: {K} != {K2}")

        out = TieredArray((M, N), dtype="float32", page_size_mb=self._buf.page_size // (1024 * 1024))
        _openkl.tiered_tiled_matmul(self._buf, other._buf, out._buf, M, K, N)
        return out

    def to_numpy(self) -> np.ndarray:
        """Materialize array into NumPy ndarray."""
        if self._itemsize == 4:
            raw = self._buf.to_numpy_float32(self._size)
            return raw.reshape(self._shape)
        else:
            data = [self[i] for i in range(self._size)]
            return np.array(data, dtype=self._np_dtype).reshape(self._shape)


def tiered_array(
    shape: Union[int, Tuple[int, ...]],
    dtype: str = "float32",
    page_size_mb: int = 2,
    name_hint: str = ""
) -> TieredArray:
    """
    Create a transparent virtual N-D array backed by tiered memory.
    """
    return TieredArray(shape, dtype=dtype, page_size_mb=page_size_mb, name_hint=name_hint)
