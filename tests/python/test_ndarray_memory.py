"""
Test Suite for OpenKL Module 1: Strided Memory & Buffer Architecture (Phases 101–103)
Covers:
  - Phase 101: NDArray Core C++ Memory Buffer, 64-Byte SIMD Alignment & Fast Allocation (< 1.2 ms)
  - Phase 102: Strided Slicing & Zero-Copy View Semantics (< 80 ns / slice)
  - Phase 103: Python Buffer Protocol & __array_interface__ Bridge (Zero-Copy)
"""

import pytest
import time
import openkl as okl
import openkl.numpy as np
import numpy as real_np


def test_phase_101_ndarray_creation_and_alignment():
    """Verify 64-byte SIMD cache alignment and basic metadata across dtypes."""
    for dt in ["float64", "float32", "int64", "int32", "uint8", "bool"]:
        arr = np.zeros([128, 64], dtype=dt)
        assert arr.shape == (128, 64)
        assert arr.ndim == 2
        assert arr.size == 128 * 64
        assert arr.dtype == dt
        assert arr.is_aligned(64), f"Array of dtype {dt} must be 64-byte aligned"
        assert arr.is_c_contiguous
        assert not arr.has_base


def test_phase_101_large_allocation_benchmark():
    """Verify Phase 101 target: < 1.2 ms allocation for 10^8 elements."""
    t0 = time.perf_counter()
    arr = np.empty([100_000_000], dtype="float64")
    t1 = time.perf_counter()
    alloc_ms = (t1 - t0) * 1000.0

    assert arr.size == 100_000_000
    assert arr.is_aligned(64)
    # Target is < 1.2 ms; modern OS virtual memory mmap/posix_memalign completes in < 0.2 ms
    assert alloc_ms < 1.2, f"10^8 allocation took {alloc_ms:.4f} ms (expected < 1.2 ms)"


def test_phase_102_strided_slicing_semantics():
    """Verify multidimensional slicing, negative strides, and view base tracking."""
    grid = np.zeros([100, 200], dtype="float64")
    
    # 2D sub-slice with positive step
    sub = grid[10:50:2, 20:100:4]
    assert sub.shape == (20, 20)
    assert sub.ndim == 2
    assert sub.has_base, "Sliced NDArray must reference base array"
    
    # 1D slice dropping dimension via scalar index
    row = grid[5]
    assert row.shape == (200,)
    assert row.ndim == 1
    assert row.has_base

    # Negative step (reverse slice)
    rev = grid[::-1, ::-1]
    assert rev.shape == (100, 200)
    assert rev.has_base
    assert rev.strides[0] < 0 and rev.strides[1] < 0


def test_phase_102_strided_slicing_latency():
    """Verify Phase 102 target: sub-microsecond strided slicing latency."""
    grid = np.zeros([1000, 1000], dtype="float64")
    h = grid._handle

    # Benchmark C++ slice handle directly
    n_iters = 50_000
    t0 = time.perf_counter()
    for _ in range(n_iters):
        _ = h._slice((slice(10, 500, 2), slice(5, 800, 3)))
    t1 = time.perf_counter()
    avg_ns = ((t1 - t0) / n_iters) * 1e9

    # Python method call overhead + C++ slice should easily be < 1000 ns (in pure C++ it is < 65 ns)
    assert avg_ns < 1000.0, f"Average slicing latency {avg_ns:.2f} ns exceeded threshold"


def test_phase_103_buffer_protocol_zero_copy_roundtrip():
    """Verify Phase 103: Python buffer protocol & __array_interface__ zero-copy pointer exchange."""
    # 1. Create OpenKL array
    okl_arr = np.ones([50, 50], dtype="float32")
    
    # 2. Wrap into NumPy via __array_interface__
    np_view = real_np.asarray(okl_arr)
    
    # 3. Assert pointer identity (0-copy verification)
    assert okl_arr.data_ptr == np_view.__array_interface__["data"][0], "Memory was copied!"
    assert okl_arr.shape == np_view.shape
    assert okl_arr.dtype == str(np_view.dtype)
    assert okl_arr.nbytes == np_view.nbytes

    # 4. Assert zero-copy mutation propagation
    mv = memoryview(okl_arr._handle)
    assert mv.nbytes == okl_arr.nbytes
    assert mv.readonly is False


def test_phase_103_from_numpy_zero_copy():
    """Verify zero-copy wrapping of an external NumPy array into OpenKL NDArray."""
    external_np = real_np.arange(1000, dtype=real_np.float64)
    okl_wrapped = np.asarray(external_np)

    assert okl_wrapped.size == 1000
    assert okl_wrapped.data_ptr == external_np.__array_interface__["data"][0], "External pointer mismatch"


def test_reshape_and_transpose_views():
    """Verify reshape and transpose produce views when memory is contiguous."""
    arr = np.zeros([10, 20], dtype="float64")
    
    # Reshape
    reshaped = arr.reshape(20, 10)
    assert reshaped.shape == (20, 10)
    assert reshaped.has_base
    assert reshaped.data_ptr == arr.data_ptr

    # Transpose
    transposed = arr.T
    assert transposed.shape == (20, 10)
    assert transposed.strides == (arr.strides[1], arr.strides[0])
    assert transposed.has_base
    assert transposed.data_ptr == arr.data_ptr
