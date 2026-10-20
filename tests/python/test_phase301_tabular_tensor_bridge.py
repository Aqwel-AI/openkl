"""
Test Suite for Phase 301: Zero-Copy Tabular <-> Tensor Bridge
Validates bidirectional zero-copy views, pointer identity, live mutation,
single-column 1D views, and copy-fallback semantics between DataFrame and NDArray.
"""

import pytest
import numpy as np
import openkl as okl
from openkl import array as ka


class TestPhase301TabularTensorBridge:
    def test_tensor_to_dataframe_view_zero_copy_pointers(self):
        """Verify that DataFrame created from 2D tensor views the exact same memory."""
        rows, cols = 100, 4
        col_names = ["alpha", "beta", "gamma", "delta"]
        t = ka.zeros((rows, cols), dtype="float64", order="F")

        # Create DataFrame view
        df = t.to_dataframe_view(columns=col_names)

        # 1. Pointer identity check
        assert df.data_ptr == t.data_ptr, "DataFrame root pointer must match tensor pointer"
        assert df["alpha"].data_ptr == t.data_ptr, "First column pointer must match tensor pointer"

        # 2. Stride check: each column must start exactly rows * 8 bytes after previous
        itemsize = 8  # float64
        col_stride = rows * itemsize
        for j in range(cols):
            expected_ptr = t.data_ptr + j * col_stride
            assert df[col_names[j]].data_ptr == expected_ptr, f"Col {j} pointer mismatch"

    def test_bidirectional_live_mutation(self):
        """Verify modifying tensor modifies DataFrame, and modifying view modifies tensor."""
        rows, cols = 10, 3
        t = ka.zeros((rows, cols), dtype="float64", order="F")
        df = t.to_dataframe_view(columns=["c0", "c1", "c2"])

        # Initial check
        assert float(t[3, 1]) == 0.0
        assert df["c1"][3] == 0.0

        # Tensor -> DataFrame mutation
        t[3, 1] = 42.5
        assert float(t[3, 1]) == 42.5
        assert df["c1"][3] == 42.5, "DataFrame must immediately reflect tensor mutation"

        # DataFrame view -> Tensor mutation
        t_view = df.to_tensor_view()
        assert t_view.data_ptr == t.data_ptr
        t_view[7, 2] = 888.125

        assert df["c2"][7] == 888.125, "DataFrame must reflect view mutation"
        assert float(t[7, 2]) == 888.125, "Original tensor must reflect view mutation"

    def test_roundtrip_tensor_view_properties(self):
        """Verify shape, strides, and memory layout preserved across roundtrip."""
        rows, cols = 250, 5
        t = ka.ones((rows, cols), dtype="float32", order="F")
        df = t.to_dataframe_view()

        assert df.shape == (rows, cols)
        assert df.can_zero_copy_tensor_view() is True

        t_roundtrip = df.to_tensor_view()
        assert t_roundtrip.data_ptr == t.data_ptr
        assert t_roundtrip.shape == (rows, cols)
        # float32: itemsize=4, row_stride=4, col_stride=rows*4=1000
        assert t_roundtrip.strides == (4, rows * 4)

    def test_single_column_1d_tensor_view(self):
        """Verify Series.to_tensor_view() produces a 1D zero-copy NDArray."""
        rows = 64
        t = ka.zeros((rows, 2), dtype="float64", order="F")
        df = t.to_dataframe_view(["x", "y"])

        series_y = df["y"]
        arr1d = series_y.to_tensor_view()

        assert arr1d.ndim == 1
        assert arr1d.shape == (rows,)
        assert arr1d.data_ptr == series_y.data_ptr

        # Mutate 1D array, check Series
        arr1d[5] = 12345.0
        assert series_y[5] == 12345.0
        assert float(t[5, 1]) == 12345.0

    def test_dataframe_from_tensor_view_classmethod(self):
        """Verify DataFrame.from_tensor_view(tensor) classmethod."""
        t = ka.zeros((50, 6), dtype="int32", order="F")
        t[12, 4] = 9999

        df = okl.DataFrame.from_tensor_view(t)
        assert df.shape == (50, 6)
        assert df.data_ptr == t.data_ptr
        assert df["col_4"][12] == 9999

    def test_create_contiguous_table_utility(self):
        """Verify Table.create_contiguous creates a single contiguous buffer."""
        num_rows = 128
        col_names = ["feat_0", "feat_1", "feat_2", "feat_3"]
        df = okl.DataFrame.create_contiguous(num_rows, col_names, dtype="float64")

        assert df.shape == (128, 4)
        assert df.can_zero_copy_tensor_view() is True

        t_view = df.to_tensor_view()
        assert t_view.data_ptr == df.data_ptr
        assert t_view.shape == (128, 4)

    def test_non_contiguous_copy_behavior(self):
        """Verify that separate column allocations require copy=True to form a 2D tensor."""
        # Standard dict of separate lists creates separate column buffers
        df = okl.DataFrame({
            "a": [1.0, 2.0, 3.0],
            "b": [4.0, 5.0, 6.0]
        })

        # Columns were allocated independently, so they cannot form a contiguous 2D view
        assert df.can_zero_copy_tensor_view() is False

        # copy=False must raise ValueError / Exception
        with pytest.raises(Exception):
            df.to_tensor_view(copy=False)

        # copy=True must succeed and pack into a valid 2D tensor
        t_copied = df.to_tensor_view(copy=True)
        assert t_copied.shape == (3, 2)
        assert float(t_copied[0, 0]) == 1.0
        assert float(t_copied[2, 1]) == 6.0

    def test_large_scale_zero_copy_stress(self):
        """Verify zero-copy bridge on a large 100,000 rows x 32 columns tensor."""
        rows, cols = 100_000, 32
        t = ka.zeros((rows, cols), dtype="float32", order="F")

        df = t.to_dataframe_view([f"col_{i}" for i in range(cols)])
        assert df.data_ptr == t.data_ptr
        assert df.shape == (100_000, 32)

        # Mutate elements across edges
        t[0, 0] = 1.0
        t[rows - 1, cols - 1] = 99.0

        assert df["col_0"][0] == 1.0
        assert df[f"col_{cols - 1}"][rows - 1] == 99.0

        # Roundtrip view
        t_view = df.to_tensor_view()
        assert t_view.data_ptr == t.data_ptr
        assert float(t_view[0, 0]) == 1.0
        assert float(t_view[rows - 1, cols - 1]) == 99.0
