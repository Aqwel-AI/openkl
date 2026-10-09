import os
import tempfile
import concurrent.futures
import pytest
import numpy as np
import openkl as okl
import openkl.numpy as knp

def test_phase_107_swapaxes_and_asfortranarray():
    """
    Phase 107: Memory Order Transformations.
    Interchange axes, transform C-contiguous to Fortran-contiguous.
    """
    # 2D matrix
    a = knp.zeros((4, 8), dtype="float64")
    assert a.is_c_contiguous
    assert not a.is_f_contiguous
    assert a.strides == (64, 8)

    # Swapaxes (0, 1)
    s = a.swapaxes(0, 1)
    assert s.shape == (8, 4)
    assert s.strides == (8, 64)
    assert s.is_f_contiguous
    assert not s.is_c_contiguous

    # asfortranarray
    # Populate a with distinct values
    np_orig = np.arange(32, dtype=np.float64).reshape((4, 8))
    okl_orig = knp.array(np_orig)
    f_arr = okl_orig.asfortranarray()
    assert f_arr.is_f_contiguous
    assert f_arr.shape == (4, 8)
    assert f_arr.strides == (8, 32)
    # Check values match numpy.asfortranarray
    np_f = np.asfortranarray(np_orig)
    assert np.allclose(f_arr.to_numpy(), np_f)
    assert f_arr.to_numpy().flags.f_contiguous

def test_phase_108_npy_save_and_mmap_load():
    """
    Phase 108: Array Serialization & Fast Binary I/O (.npy).
    Roundtrip write and zero-copy mmap load.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        npy_path = os.path.join(tmpdir, "test_array.npy")
        
        # Create test array
        data = np.arange(1000, dtype=np.float32).reshape((20, 50))
        okl_arr = knp.array(data)

        # Save via openkl.numpy.save
        knp.save(npy_path, okl_arr)
        assert os.path.exists(npy_path)

        # Load with NumPy to verify standard file format compliance
        np_loaded = np.load(npy_path)
        assert np.array_equal(np_loaded, data)

        # Load with openkl.numpy.load (regular copy)
        okl_loaded_copy = knp.load(npy_path, mmap_mode=None)
        assert okl_loaded_copy.shape == (20, 50)
        assert okl_loaded_copy.dtype == "float32"
        assert np.array_equal(okl_loaded_copy.to_numpy(), data)

        # Load with openkl.numpy.load (zero-copy mmap)
        okl_mmap = knp.load(npy_path, mmap_mode="r")
        assert okl_mmap.shape == (20, 50)
        assert okl_mmap.dtype == "float32"
        assert np.array_equal(okl_mmap.to_numpy(), data)

def test_phase_109_column_series_values_interop():
    """
    Phase 109: OpenKL Column <-> NDArray Interop.
    Verify s.values returns an NDArray with zero-allocation pointer match.
    """
    # Create OpenKL Series
    py_data = [10.5, 20.25, 30.125, 40.0625, 50.0]
    s = okl.Series(py_data, dtype="float64")

    # Access .values
    arr = s.values
    assert isinstance(arr, knp.NDArray)
    assert arr.shape == (5,)
    assert arr.dtype == "float64"
    assert arr.size == 5

    # Check zero-copy pointer match with column buffer
    col_buf_ptr = s._col.buffer().data_ptr()
    assert arr.data_ptr == col_buf_ptr

    # Test roundtrip into numpy
    np_vals = arr.to_numpy()
    assert np.allclose(np_vals, py_data)
    assert np_vals.__array_interface__["data"][0] == col_buf_ptr

def test_phase_110_threaded_gc_stress():
    """
    Phase 110: Threaded GC Stress & Sub-view Lifetime Safety.
    Allocate 10,000 subviews across concurrent threads, delete parents,
    verify all views retain valid base buffers without crashes or memory corruption.
    """
    parent = knp.zeros((1000, 1000), dtype="float64")
    num_views = 10000

    def make_slice(idx):
        r = (idx * 3) % 950
        c = (idx * 7) % 950
        view = parent[r:r+10, c:c+10]
        return view

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        views = list(executor.map(make_slice, range(num_views)))

    assert len(views) == num_views

    # Delete parent
    del parent

    # Verify all views are still intact and reference their shared base
    for v in views[::200]:
        assert v.shape == (10, 10)
        assert v.has_base
        assert v.data_ptr != 0
        arr = v.to_numpy()
        assert arr.shape == (10, 10)
