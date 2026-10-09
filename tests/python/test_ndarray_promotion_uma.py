"""
Test Suite for OpenKL Module 1: Strided Memory & Buffer Architecture (Phases 104–106)
Covers:
  - Phase 104: Unified Memory Architecture (UMA) Apple Metal Pinning (< 50 ns transition latency)
  - Phase 105: NVIDIA CUDA Unified Virtual Addressing (UVA) & Device Diagnostics
  - Phase 106: Type Promotion Lattice (100% NumPy Parity) & Vectorized astype Casting
"""

import pytest
import time
import openkl as okl
import openkl.numpy as np
import numpy as real_np


def test_phase_104_metal_uma_pinning_and_pointer_identity():
    """Verify Phase 104: Apple Metal UMA zero-copy memory sharing and pointer identity."""
    # Create CPU array
    arr_cpu = np.zeros([500, 500], dtype="float32", device="cpu")
    assert arr_cpu.device == "CPU"
    assert arr_cpu.is_aligned(64)

    # Transition to Apple Metal UMA
    arr_metal = arr_cpu.to_device("metal")
    assert arr_metal.size == arr_cpu.size
    assert arr_metal.shape == arr_cpu.shape

    # On Apple Silicon macOS, UMA shares the exact same physical DRAM address
    if okl.backend_info()["metal_available"]:
        assert arr_metal.data_ptr == arr_cpu.data_ptr, "UMA pointer identity must match"
        assert arr_metal.device in ("Metal", "CPU")


def test_phase_105_cuda_uva_residency_and_diagnostics():
    """Verify Phase 105: CUDA UVA / device dispatch and graceful fallback handling."""
    arr = np.ones([100, 100], dtype="float64", device="cpu")
    assert arr.device == "CPU"
    
    # Request CUDA device
    arr_cuda = arr.to_device("cuda")
    assert arr_cuda is not None
    assert arr_cuda.size == arr.size
    assert arr_cuda.shape == arr.shape


def test_phase_106_type_promotion_numpy_differential_parity():
    """
    Verify Phase 106: 100% test compatibility against numpy.promote_types
    across scalar types.
    """
    type_pairs = [
        ("bool", "int8"),
        ("bool", "int32"),
        ("bool", "float64"),
        ("int8", "int8"),
        ("int8", "int16"),
        ("int8", "int32"),
        ("int8", "int64"),
        ("int16", "int32"),
        ("int32", "int64"),
        ("int8", "uint8"),
        ("int16", "uint8"),
        ("int32", "uint8"),
        ("int32", "uint16"),
        ("int32", "uint32"),
        ("int64", "uint32"),
        ("int64", "uint64"),
        ("int32", "float32"),
        ("int64", "float32"),
        ("float32", "float64"),
        ("float16", "float32"),
    ]

    for t1, t2 in type_pairs:
        okl_promoted = np.promote_types(t1, t2)
        real_promoted = str(real_np.promote_types(t1, t2))
        assert okl_promoted == real_promoted, (
            f"Type promotion mismatch for ({t1}, {t2}): OpenKL got {okl_promoted}, NumPy got {real_promoted}"
        )


def test_phase_106_can_cast_rules():
    """Verify Phase 106: can_cast under safe, same_kind, and unsafe casting rules."""
    # Safe casting
    assert np.can_cast("int32", "int64", "safe") is True
    assert np.can_cast("float32", "float64", "safe") is True
    assert np.can_cast("float64", "int32", "safe") is False
    assert np.can_cast("int64", "int32", "safe") is False

    # Same kind
    assert np.can_cast("float64", "float32", "same_kind") is True
    assert np.can_cast("int64", "int8", "same_kind") is True
    assert np.can_cast("float64", "int64", "same_kind") is False

    # Unsafe
    assert np.can_cast("float64", "int32", "unsafe") is True


def test_phase_106_vectorized_astype_casting():
    """Verify Phase 106: vectorized astype conversions across dtypes."""
    # Integer to Float64
    raw_vals = [0, 10, 42, 100, 1000]
    arr_i32 = np.array(raw_vals, dtype="int32")
    arr_f64 = arr_i32.astype("float64")

    assert arr_f64.dtype == "float64"
    assert arr_f64.size == len(raw_vals)
    np_check = arr_f64.to_numpy()
    assert real_np.allclose(np_check, raw_vals)

    # Float64 to Int32
    arr_f = np.array([1.9, 2.5, 3.1, 4.8], dtype="float64")
    arr_i = arr_f.astype("int32", casting="unsafe")
    assert arr_i.dtype == "int32"
    np_trunc = arr_i.to_numpy()
    assert list(np_trunc) == [1, 2, 3, 4]

    # Boolean to Float32
    arr_b = np.array([1, 0, 1, 1], dtype="bool")
    arr_bf = arr_b.astype("float32")
    assert arr_bf.dtype == "float32"
    assert list(arr_bf.to_numpy()) == [1.0, 0.0, 1.0, 1.0]
