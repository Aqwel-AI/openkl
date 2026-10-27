"""
OpenKL Phase 308: Zero-Copy POSIX Shared Memory Ring-Buffer Tensor IPC (openkl.ipc).

Provides lock-free, microsecond inter-process tensor queues over atomic POSIX
shared memory (shm_open, mmap), eliminating pickle serialization overhead
and Python multiprocessing socket bottleneck.
"""

from typing import List, Tuple, Optional, Union, Any
import numpy as np

try:
    from . import _openkl
except (ImportError, ValueError):
    try:
        from .. import _openkl
    except ImportError:
        import _openkl

from .ndarray import NDArray


def _parse_dtype(dtype: Union[str, np.dtype, Any]) -> _openkl.DataType:
    if isinstance(dtype, _openkl.DataType):
        return dtype
    dt_str = str(dtype).lower().strip()
    if "float32" in dt_str or dt_str == "f32" or dt_str == "f4" or dt_str == "float":
        return _openkl.DataType.Float32
    elif "float64" in dt_str or dt_str == "f64" or dt_str == "f8" or dt_str == "double":
        return _openkl.DataType.Float64
    elif "int32" in dt_str or dt_str == "i32" or dt_str == "i4":
        return _openkl.DataType.Int32
    elif "int64" in dt_str or dt_str == "i64" or dt_str == "i8":
        return _openkl.DataType.Int64
    elif "int8" in dt_str or dt_str == "i8":
        return _openkl.DataType.Int8
    elif "uint8" in dt_str or dt_str == "u8":
        return _openkl.DataType.UInt8
    return _openkl.DataType.Float32


class SharedTensorQueue:
    """
    Lock-free atomic tensor ring-buffer queue over POSIX shared memory.
    """

    def __init__(
        self,
        name: str,
        shape: Optional[Union[List[int], Tuple[int, ...]]] = None,
        dtype: Union[str, np.dtype, Any] = "float32",
        capacity: int = 16,
        create: bool = True,
        unlink_on_exit: bool = False,
    ):
        self.name = name
        self.unlink_on_exit = unlink_on_exit
        self._is_creator = create

        if create:
            if shape is None:
                raise ValueError("Must provide 'shape' when creating a new SharedTensorQueue")
            parsed_dt = _parse_dtype(dtype)
            shape_list = [int(d) for d in shape]
            self._ring = _openkl.IPCTensorRingBuffer.create(
                name, shape_list, parsed_dt, int(capacity), True
            )
        else:
            self._ring = _openkl.IPCTensorRingBuffer.attach(name, 5000)

    @classmethod
    def attach(cls, name: str, timeout_ms: int = 5000) -> "SharedTensorQueue":
        """Attach to an existing shared memory queue by name."""
        instance = cls.__new__(cls)
        instance.name = name
        instance.unlink_on_exit = False
        instance._is_creator = False
        instance._ring = _openkl.IPCTensorRingBuffer.attach(name, timeout_ms)
        return instance

    def put(self, tensor: Any, block: bool = True, timeout: Optional[float] = 1.0) -> bool:
        """
        Push a tensor into the ring buffer.
        """
        timeout_us = int(timeout * 1_000_000) if timeout is not None else 1_000_000
        from . import array as ka
        if not isinstance(tensor, NDArray):
            if isinstance(tensor, np.ndarray):
                tensor = ka(tensor)
            else:
                tensor = ka(tensor)

        target_dt_name = self._ring.dtype().name.lower()
        if hasattr(tensor, "dtype") and str(tensor.dtype).lower() != target_dt_name:
            tensor = tensor.astype(target_dt_name)

        h = getattr(tensor, "_handle", tensor)
        return self._ring.push(h, block, timeout_us)

    def get(self, block: bool = True, timeout: Optional[float] = 1.0, zero_copy: bool = False) -> Optional[NDArray]:
        """
        Pop a tensor from the ring buffer.
        If zero_copy=True, returns an NDArray view directly over shared memory without copying.
        """
        timeout_us = int(timeout * 1_000_000) if timeout is not None else 1_000_000
        if zero_copy:
            raw = self._ring.pop_zero_copy(block, timeout_us)
        else:
            raw = self._ring.pop(block, timeout_us)

        if raw is None:
            return None
        return NDArray(raw)

    def acquire_write(self, block: bool = True, timeout: Optional[float] = 1.0) -> Tuple[Optional[NDArray], int]:
        """
        Acquire a slot view for direct zero-copy write in shared memory.
        """
        timeout_us = int(timeout * 1_000_000) if timeout is not None else 1_000_000
        view, slot_idx = self._ring.acquire_write_slot(block, timeout_us)
        if view is None:
            return None, 0
        return NDArray(view), slot_idx

    def commit_write(self, slot_idx: int) -> bool:
        """Commit a previously acquired write slot to make it visible to consumers."""
        return self._ring.commit_write_slot(slot_idx)

    def qsize(self) -> int:
        """Return the current number of queued tensors."""
        return self._ring.size()

    def empty(self) -> bool:
        """Return True if queue is empty."""
        return self._ring.is_empty()

    def full(self) -> bool:
        """Return True if queue is full."""
        return self._ring.is_full()

    @property
    def capacity(self) -> int:
        return self._ring.capacity()

    @property
    def shape(self) -> List[int]:
        return list(self._ring.shape())

    def get_stats(self) -> dict:
        return self._ring.get_stats()

    def close(self) -> None:
        if hasattr(self, "_ring") and self._ring is not None:
            self._ring.close()

    def unlink(self) -> None:
        if hasattr(self, "_ring") and self._ring is not None:
            self._ring.unlink()

    def __enter__(self) -> "SharedTensorQueue":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.unlink_on_exit and self._is_creator:
            self.unlink()
        self.close()


def RingQueue(
    name: str,
    shape: Optional[Union[List[int], Tuple[int, ...]]] = None,
    dtype: Union[str, np.dtype, Any] = "float32",
    capacity: int = 16,
    create: bool = True,
    unlink_on_exit: bool = False,
) -> SharedTensorQueue:
    """
    Context manager and factory for OpenKL POSIX Shared Memory Ring Queues.
    
    Usage:
        >>> with okl.ipc.RingQueue("my_queue", shape=[1024, 1024], capacity=16) as q:
        ...     q.put(tensor)
    """
    return SharedTensorQueue(
        name=name,
        shape=shape,
        dtype=dtype,
        capacity=capacity,
        create=create,
        unlink_on_exit=unlink_on_exit,
    )


# Expose underlying C++ ring buffer class
IPCTensorRingBuffer = getattr(_openkl, "IPCTensorRingBuffer", None)
SharedTensorRingBuffer = getattr(_openkl, "IPCTensorRingBuffer", None)

try:
    from .storage.ipc import SharedMemoryTable, SharedMemoryRingBuffer
except Exception:
    pass
