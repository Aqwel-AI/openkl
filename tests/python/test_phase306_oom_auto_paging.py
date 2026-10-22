"""
Test Suite for Phase 306: Transparent Memory Tiering & Automatic NVMe OOM Paging
Track T: Heterogeneous Memory Resilience & Co-Execution
Validates that OpenKL eliminates OutOfMemoryError and SIGKILL crashes by segmenting
tensor buffers into virtual memory pages and automatically evacuating LRU pages to NVMe.
"""

import pytest
import numpy as np
import openkl as okl


class TestPhase306OomAutoPaging:
    def setup_method(self):
        okl.reset_memory_tier()

    def teardown_method(self):
        okl.reset_memory_tier()

    def test_memory_limit_configuration_and_stats(self):
        """Verify parsing memory limit strings and tracking runtime tier statistics."""
        okl.set_memory_limit("512MB", auto_spill=True, spill_path="/tmp/openkl_tier_test", watermark_ratio=0.85)
        stats = okl.get_memory_stats()

        assert stats["ram_limit_bytes"] == 512 * 1024 * 1024
        assert np.isclose(stats["watermark_ratio"], 0.85)
        assert stats["auto_spill"] is True
        assert stats["spill_path"] == "/tmp/openkl_tier_test"

    def test_auto_eviction_when_exceeding_budget(self):
        """
        Allocate a 16MB virtual array under an 8MB physical limit with 75% watermark (6MB).
        Writing all elements must trigger automatic NVMe eviction while keeping RAM usage <= 8MB.
        """
        ram_limit = 8 * 1024 * 1024
        okl.set_memory_limit(ram_limit, auto_spill=True, watermark_ratio=0.75)

        # 4 million float32 elements = 16,000,000 bytes (~16MB)
        num_elements = 4_000_000
        arr = okl.tiered_array(num_elements, dtype="float32", page_size_mb=1)

        assert arr.size == num_elements
        assert arr.nbytes == num_elements * 4
        assert arr.num_pages == 16

        # Fill array with 5.0
        arr.fill(5.0)

        stats = okl.get_memory_stats()
        # Evictions must have occurred because 16MB > 6MB threshold
        assert stats["evictions"] > 0
        assert stats["current_ram_bytes"] <= ram_limit

    def test_transparent_fault_loading_and_data_integrity(self):
        """
        Verify that reading from previously evicted pages fault-loads them transparently
        with bit-exact value preservation.
        """
        ram_limit = 4 * 1024 * 1024
        okl.set_memory_limit(ram_limit, auto_spill=True, watermark_ratio=0.80)

        # 8 pages of 1MB = 8MB (2x physical limit)
        arr = okl.tiered_array(2_000_000, dtype="float32", page_size_mb=1)

        # Write unique marker at the beginning of each 1MB page (every 250,000 floats)
        for p in range(8):
            idx = p * 250_000
            arr[idx] = float(p * 111.0)

        stats_after_write = okl.get_memory_stats()
        assert stats_after_write["evictions"] > 0

        # Read back markers: earlier pages must have been evicted and will fault-load
        initial_faults = stats_after_write["page_faults"]
        for p in range(8):
            idx = p * 250_000
            val = arr[idx]
            assert np.isclose(val, float(p * 111.0), atol=1e-5)

        stats_after_read = okl.get_memory_stats()
        assert stats_after_read["page_faults"] > initial_faults

    def test_out_of_core_streaming_reduction(self):
        """
        Verify sum reduction streaming across tiered pages without loading all into RAM.
        """
        okl.set_memory_limit("4MB", auto_spill=True, watermark_ratio=0.75)

        # 4 million float32s = 16MB
        n = 4_000_000
        arr = okl.tiered_array(n, dtype="float32", page_size_mb=1)
        arr.fill(2.5)

        total = arr.sum()
        expected = float(n) * 2.5
        assert np.isclose(total, expected, rtol=1e-5)

    def test_out_of_core_elementwise_addition(self):
        """
        Verify element-wise addition between two tiered arrays with page paging.
        """
        okl.set_memory_limit("6MB", auto_spill=True, watermark_ratio=0.75)

        n = 2_000_000  # 8MB per array
        a = okl.tiered_array(n, dtype="float32", page_size_mb=1)
        b = okl.tiered_array(n, dtype="float32", page_size_mb=1)

        a.fill(10.0)
        b.fill(25.0)

        c = a + b
        assert c.size == n

        # Sample values across pages
        for idx in [0, 500_000, 1_000_000, 1_999_999]:
            assert np.isclose(c[idx], 35.0, atol=1e-5)

    def test_out_of_core_tiled_matrix_multiplication(self):
        """
        Verify tiled 2D matrix multiplication on tiered buffers.
        """
        okl.set_memory_limit("4MB", auto_spill=True, watermark_ratio=0.80)

        dim = 128
        a = okl.tiered_array((dim, dim), dtype="float32", page_size_mb=1)
        b = okl.tiered_array((dim, dim), dtype="float32", page_size_mb=1)

        a.fill(1.5)
        b.fill(2.0)

        # C = A @ B -> C[i, j] = sum_k(1.5 * 2.0) = 128 * 3.0 = 384.0
        c = a.matmul(b)
        assert c.shape == (dim, dim)

        np_c = c.to_numpy()
        assert np.allclose(np_c, 384.0, atol=1e-4)

    def test_virtual_tensor_stress_beyond_ram_limit(self):
        """
        Stress test: Allocate a 256MB virtual tensor under a tight 16MB physical RAM budget.
        NumPy / PyTorch would either OOM or swap thrash. OpenKL must complete reduction cleanly.
        """
        physical_limit_bytes = 16 * 1024 * 1024
        okl.set_memory_limit(physical_limit_bytes, auto_spill=True, watermark_ratio=0.75)

        # 64 million float32 elements = 256,000,000 bytes (~256MB, 16x larger than physical RAM limit!)
        n_elems = 64_000_000
        arr = okl.tiered_array(n_elems, dtype="float32", page_size_mb=2)
        assert arr.nbytes == n_elems * 4
        assert arr.num_pages == 123

        # Stream fill
        arr.fill(1.25)

        stats = okl.get_memory_stats()
        # High number of evictions must have occurred safely
        assert stats["evictions"] > 100
        assert stats["current_ram_bytes"] <= physical_limit_bytes

        # Stream sum reduction
        red_sum = arr.sum()
        expected = float(n_elems) * 1.25
        assert np.isclose(red_sum, expected, rtol=1e-4)
