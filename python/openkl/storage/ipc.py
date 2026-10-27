"""
Zero-Copy Inter-Process Shared Memory (IPC) & Memory-Mapped Ring-Buffers (Phase 27).

Allows multiple independent OS processes (Python workers, microservices) to query
the same in-memory openkl.Table with zero memory duplication at memory bus speeds (100+ GB/s).
"""

import mmap
import struct
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from multiprocessing import shared_memory

from ..core.dataframe import DataFrame
from ..core.series import Series

MAGIC_OKLS = 0x4F4B4C53
HEADER_FORMAT = "<IIQQII" # magic (I), version (I), total_size (Q), num_rows (Q), num_cols (I), flags (I)
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
COL_DESC_FORMAT = "<64sIQQ" # name (64s), type (I), offset (Q), length (Q)
COL_DESC_SIZE = struct.calcsize(COL_DESC_FORMAT)


def _align64(n: int) -> int:
    return (n + 63) & ~63


class SharedMemoryTable:
    """Zero-copy cross-process tabular sharing using POSIX shared memory."""

    @classmethod
    def create(cls, name: str, df: DataFrame) -> "SharedMemoryTable":
        """Publish an OpenKL DataFrame into shared memory."""
        if ".." in name:
            raise ValueError("Invalid shared memory name: directory traversal detected")
        shm_name = name.lstrip("/")
        num_cols = len(df.columns)
        num_rows = len(df)

        header_bytes = _align64(HEADER_SIZE)
        descs_bytes = _align64(num_cols * COL_DESC_SIZE)
        current_offset = header_bytes + descs_bytes

        col_meta = []
        for col_name in df.columns:
            arr = df[col_name].to_numpy()
            dtype_code = 1 if arr.dtype == np.float64 else 0 # 0 for float32/generic
            byte_len = arr.nbytes
            col_meta.append((col_name, dtype_code, current_offset, byte_len, arr))
            current_offset += _align64(byte_len)

        total_size = current_offset

        # Unlink previous if exists
        try:
            old_shm = shared_memory.SharedMemory(name=shm_name)
            old_shm.close()
            old_shm.unlink()
        except FileNotFoundError:
            pass

        shm = shared_memory.SharedMemory(name=shm_name, create=True, size=total_size)

        # Write header
        hdr_data = struct.pack(HEADER_FORMAT, MAGIC_OKLS, 1, total_size, num_rows, num_cols, 0)
        shm.buf[:HEADER_SIZE] = hdr_data

        # Write column descriptors
        for i, (col_name, dtype_code, offset, byte_len, arr) in enumerate(col_meta):
            desc_offset = header_bytes + i * COL_DESC_SIZE
            c_name_bytes = col_name.encode('utf-8')[:63].ljust(64, b'\0')
            desc_data = struct.pack(COL_DESC_FORMAT, c_name_bytes, dtype_code, offset, byte_len)
            shm.buf[desc_offset:desc_offset + COL_DESC_SIZE] = desc_data

            # Copy column buffer
            shm.buf[offset:offset + byte_len] = arr.tobytes()

        instance = cls()
        instance.name = shm_name
        instance._shm = shm
        instance._df = df
        instance.is_owner = True
        return instance

    @classmethod
    def attach(cls, name: str) -> DataFrame:
        """Attach to an existing shared memory table zero-copy."""
        shm_name = name.lstrip("/")
        shm = shared_memory.SharedMemory(name=shm_name, create=False)

        hdr_data = shm.buf[:HEADER_SIZE]
        magic, ver, total_size, num_rows, num_cols, flags = struct.unpack(HEADER_FORMAT, hdr_data)
        if magic != MAGIC_OKLS:
            raise ValueError(f"Invalid magic 0x{magic:X} in shared memory table")

        header_bytes = _align64(HEADER_SIZE)
        cols_dict = {}

        for i in range(num_cols):
            desc_offset = header_bytes + i * COL_DESC_SIZE
            desc_data = shm.buf[desc_offset:desc_offset + COL_DESC_SIZE]
            c_name_bytes, dtype_code, offset, byte_len = struct.unpack(COL_DESC_FORMAT, desc_data)
            col_name = c_name_bytes.decode('utf-8').rstrip('\0')

            dtype = np.float64 if dtype_code == 1 else np.float32
            # Create zero-copy numpy array backed directly by shared memory
            arr = np.ndarray((num_rows,), dtype=dtype, buffer=shm.buf, offset=offset)
            cols_dict[col_name] = arr

        df = DataFrame(cols_dict)
        # Keep reference to shm so buffer is not freed
        df._shm_ref = shm
        return df

    @classmethod
    def unlink(cls, name: str):
        shm_name = name.lstrip("/")
        try:
            shm = shared_memory.SharedMemory(name=shm_name, create=False)
            shm.close()
            shm.unlink()
        except FileNotFoundError:
            pass


class SharedMemoryRingBuffer:
    """Inter-process circular ring buffer for real-time micro-batching."""

    def __init__(self, name: str, capacity_bytes: int = 1024 * 1024, create: bool = True):
        self.name = name.lstrip("/")
        self.capacity = capacity_bytes
        self.total_size = _align64(16) + _align64(capacity_bytes)
        self.create = create

        if create:
            try:
                old_shm = shared_memory.SharedMemory(name=self.name)
                old_shm.close()
                old_shm.unlink()
            except FileNotFoundError:
                pass
            self._shm = shared_memory.SharedMemory(name=self.name, create=True, size=self.total_size)
            # Init write_pos=0, read_pos=0
            struct.pack_into("<QQ", self._shm.buf, 0, 0, 0)
        else:
            self._shm = shared_memory.SharedMemory(name=self.name, create=False)

        self._buf_offset = _align64(16)

    def write(self, data: bytes) -> bool:
        """Write raw bytes into ring buffer."""
        w, r = struct.unpack_from("<QQ", self._shm.buf, 0)
        available = self.capacity - (w - r)
        if len(data) > available:
            return False

        offset = w % self.capacity
        first_chunk = min(len(data), self.capacity - offset)
        self._shm.buf[self._buf_offset + offset : self._buf_offset + offset + first_chunk] = data[:first_chunk]
        if len(data) > first_chunk:
            rem = len(data) - first_chunk
            self._shm.buf[self._buf_offset : self._buf_offset + rem] = data[first_chunk:]

        struct.pack_into("<Q", self._shm.buf, 0, w + len(data))
        return True

    def read(self, num_bytes: int) -> Optional[bytes]:
        """Read bytes from ring buffer."""
        w, r = struct.unpack_from("<QQ", self._shm.buf, 0)
        available = w - r
        if available < num_bytes:
            return None

        offset = r % self.capacity
        first_chunk = min(num_bytes, self.capacity - offset)
        b1 = bytes(self._shm.buf[self._buf_offset + offset : self._buf_offset + offset + first_chunk])
        if num_bytes > first_chunk:
            rem = num_bytes - first_chunk
            b2 = bytes(self._shm.buf[self._buf_offset : self._buf_offset + rem])
            out = b1 + b2
        else:
            out = b1

        struct.pack_into("<Q", self._shm.buf, 8, r + num_bytes)
        return out

    def close(self):
        self._shm.close()
        if self.create:
            try:
                self._shm.unlink()
            except Exception:
                pass


# Phase 308: Zero-Copy POSIX Shared Memory Ring-Buffer Tensor IPC
try:
    from ..ipc import SharedTensorQueue, RingQueue, IPCTensorRingBuffer
except Exception:
    pass
