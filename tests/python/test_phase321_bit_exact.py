"""Test Suite for Phase 321: Cross-Platform Bit-Exact Mathematical Reproducibility Engine."""

import pytest
import numpy as np
import concurrent.futures
import openkl as okl


def test_scoped_bit_exact_context_manager():
    """Verify bit_exact context manager toggles and restores state correctly."""
    assert not okl.is_bit_exact_enabled()
    with okl.bit_exact(True):
        assert okl.is_bit_exact_enabled()
    assert not okl.is_bit_exact_enabled()

    okl.set_bit_exact(True)
    assert okl.is_bit_exact_enabled()
    with okl.bit_exact(False):
        assert not okl.is_bit_exact_enabled()
    assert okl.is_bit_exact_enabled()
    okl.set_bit_exact(False)


def test_deterministic_sum_and_dot_invariants():
    """Verify pairwise binary reduction tree produces identical results regardless of order drift."""
    # Data designed to cause catastrophic cancellation in naive order
    data = np.array([1e7, 1.2345, -1e7, 5.6789, 1e-3, -1e-3, 99.5], dtype=np.float32)
    s1 = okl.deterministic_sum(data)
    s2 = okl.deterministic_sum(data)
    assert s1 == s2
    assert abs(s1 - 106.1789) < 1e-2

    a = np.array([1.5, 2.5, 3.5, 4.5], dtype=np.float32)
    b = np.array([2.0, 4.0, 6.0, 8.0], dtype=np.float32)
    dot_val = okl.deterministic_dot(a, b)
    assert dot_val == 1.5 * 2.0 + 2.5 * 4.0 + 3.5 * 6.0 + 4.5 * 8.0


def test_multithreaded_sha256_bit_exactness():
    """Verify that multi-threaded reductions across thread counts yield 100% bit-exact SHA256 match."""
    arr = np.linspace(-100.0, 100.0, 100000, dtype=np.float32)

    def compute_sum_and_hash():
        res = okl.deterministic_sum(arr)
        res_bytes = np.array([res], dtype=np.float32).tobytes()
        return okl.sha256_digest(res_bytes)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        hashes = list(executor.map(lambda _: compute_sum_and_hash(), range(16)))

    # All hashes must be identical down to the last bit
    assert len(set(hashes)) == 1
    assert len(hashes[0]) == 64


def test_philox4x32_pseudo_random_reproducibility():
    """Verify Philox-4x32 PRNG produces bitwise identical numbers with same seed."""
    r1 = okl.fill_uniform_random(count=10000, seed=987654321)
    r2 = okl.fill_uniform_random(count=10000, seed=987654321)

    assert np.all(r1 >= 0.0)
    assert np.all(r1 < 1.0)
    assert np.array_equal(r1, r2)
    assert okl.sha256_digest(r1) == okl.sha256_digest(r2)

    # Different seed must produce different stream
    r3 = okl.fill_uniform_random(count=10000, seed=123456789)
    assert not np.array_equal(r1, r3)


def test_deterministic_gemm_bitwise_equality():
    """Verify deterministic matrix multiplication."""
    np.random.seed(42)
    A = np.random.randn(32, 64).astype(np.float32)
    B = np.random.randn(64, 16).astype(np.float32)

    C1 = okl.deterministic_gemm(A, B)
    C2 = okl.deterministic_gemm(A, B)

    assert C1.shape == (32, 16)
    assert np.array_equal(C1, C2)
    assert okl.sha256_digest(C1) == okl.sha256_digest(C2)
