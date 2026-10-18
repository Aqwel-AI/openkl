import os
import tempfile
import pytest
import openkl.numpy as knp
from openkl.storage import (
    save_h5, load_h5, load_h5_slice, inspect_h5,
    save_zstd, load_zstd, inspect_zstd, compress_zstd_bytes, decompress_zstd_bytes,
    cloud_save_tensor, cloud_load_tensor, cloud_load_tensor_slice, cloud_inspect_tensor,
    cloud_tensor_stats, cloud_tensor_reset_stats,
    mmap_array,
    to_arrow_ipc, to_arrow_ipc_file, from_arrow_ipc, from_arrow_ipc_file, inspect_arrow_ipc,
    to_arrow_tensor, from_arrow_tensor,
    save_parquet_tensors, load_parquet_tensor, inspect_parquet_tensors,
    create_shared_tensor_ring, attach_shared_tensor_ring
)

def test_phase_186_hdf5_connector():
    """Test Phase 186: Zero-copy scientific HDF5 connector and hyperslab slicing."""
    with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as f:
        h5_path = f.name

    try:
        a = knp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]], dtype="float32")
        b = knp.array([100, 200, 300, 400], dtype="int32")

        save_h5(h5_path, {"/group/features": a, "/group/targets": b})

        infos = inspect_h5(h5_path)
        assert len(infos) == 2
        paths = [inf["path"] for inf in infos]
        assert "/group/features" in paths
        assert "/group/targets" in paths

        # Full dataset read
        loaded_a = load_h5(h5_path, "/group/features")
        assert loaded_a.shape == (4, 3)
        assert abs(float(loaded_a[1, 1]) - 5.0) < 1e-5
        assert abs(float(loaded_a[3, 2]) - 12.0) < 1e-5

        loaded_b = load_h5(h5_path, "/group/targets")
        assert loaded_b.shape == (4,)
        assert int(loaded_b[2]) == 300

        # Hyperslab row slice read: rows 1..3
        sliced_a = load_h5_slice(h5_path, "/group/features", 1, 3)
        assert sliced_a.shape == (2, 3)
        assert abs(float(sliced_a[0, 0]) - 4.0) < 1e-5
        assert abs(float(sliced_a[1, 2]) - 9.0) < 1e-5

    finally:
        if os.path.exists(h5_path):
            os.remove(h5_path)

def test_phase_188_zstd_array_compression():
    """Test Phase 188: SIMD Zstandard-compressed tensor archives and byte-shuffle."""
    with tempfile.NamedTemporaryFile(suffix=".knpzstd", delete=False) as f:
        zstd_path = f.name

    try:
        # Create patterned floating-point tensor where byte-shuffling shines
        data = [[float(i * 10 + j) * 1.25 for j in range(8)] for i in range(16)]
        arr = knp.array(data, dtype="float32")

        save_zstd(zstd_path, arr, compression_level=3, byte_shuffle=True)

        meta = inspect_zstd(zstd_path)
        assert meta["shape"] == (16, 8)
        assert meta["byte_shuffled"] is True
        assert meta["compressed_bytes"] > 0
        assert meta["uncompressed_bytes"] == 16 * 8 * 4

        restored = load_zstd(zstd_path)
        assert restored.shape == (16, 8)
        assert abs(float(restored[5, 4]) - (54.0 * 1.25)) < 1e-4

        # In-memory compression & decompression
        comp_bytes = compress_zstd_bytes(arr, compression_level=3, byte_shuffle=True)
        assert len(comp_bytes) > 0
        dec_arr = decompress_zstd_bytes(comp_bytes)
        assert dec_arr.shape == (16, 8)
        assert abs(float(dec_arr[15, 7]) - (157.0 * 1.25)) < 1e-4

    finally:
        if os.path.exists(zstd_path):
            os.remove(zstd_path)

def test_phase_231_cloud_streaming_tensor_io():
    """Test Phase 231: Cloud storage direct streaming tensor I/O & hyperslabs."""
    cloud_tensor_reset_stats()

    uri = "mock://models-lakehouse/tensors/layer_conv.knp"
    data = [[float(i * 100 + j) for j in range(6)] for i in range(12)]
    arr = knp.array(data, dtype="float64")

    cloud_save_tensor(uri, arr)

    meta = cloud_inspect_tensor(uri)
    assert meta["shape"] == (12, 6)
    assert meta["data_offset"] == 256
    assert meta["total_bytes"] == 12 * 6 * 8

    # Download complete
    full_dl = cloud_load_tensor(uri)
    assert full_dl.shape == (12, 6)
    assert abs(float(full_dl[3, 3]) - 303.0) < 1e-5

    # Download remote hyperslab slice (rows 4..8) without downloading rest of tensor
    slice_dl = cloud_load_tensor_slice(uri, 4, 8)
    assert slice_dl.shape == (4, 6)
    assert abs(float(slice_dl[0, 0]) - 400.0) < 1e-5
    assert abs(float(slice_dl[3, 5]) - 705.0) < 1e-5

    stats = cloud_tensor_stats()
    assert stats["total_requests"] >= 3
    assert stats["total_bytes_downloaded"] > 0

def test_phase_232_mmap_array():
    """Test Phase 232: High-performance memory-mapped disk arrays."""
    with tempfile.NamedTemporaryFile(suffix=".mmap", delete=False) as f:
        mmap_path = f.name

    try:
        # Create writable memory mapped disk array
        shape = (8, 4)
        mm = mmap_array(mmap_path, dtype="float32", mode="w+", shape=shape)
        assert mm.shape == shape
        assert mm.is_open

        nd = mm.as_ndarray()
        assert nd.shape == shape

        # Mutate array via view
        for i in range(8):
            for j in range(4):
                nd[i, j] = float(i * 10 + j)

        mm.sync(async_mode=False)
        mm.prefetch(0, mm.size_bytes)
        mm.dontneed(0, mm.size_bytes)
        mm.close()
        assert not mm.is_open

        # Reopen in read-only mode and verify persistence
        mm_ro = mmap_array(mmap_path, dtype="float32", mode="r", shape=shape)
        nd_ro = mm_ro.as_ndarray()
        assert abs(float(nd_ro[5, 2]) - 52.0) < 1e-5
        assert abs(float(nd_ro[7, 3]) - 73.0) < 1e-5
        mm_ro.close()

    finally:
        if os.path.exists(mmap_path):
            os.remove(mmap_path)

def test_phase_233_arrow_tensor_bridge():
    """Test Phase 233: Apache Arrow Tensor IPC stream bridge & serialization."""
    with tempfile.NamedTemporaryFile(suffix=".ipc", delete=False) as f:
        ipc_path = f.name

    try:
        data = [[10, 20, 30], [40, 50, 60], [70, 80, 90]]
        arr = knp.array(data, dtype="int32")
        dim_names = ["batch", "tokens"]

        ipc_bytes = to_arrow_ipc(arr, dim_names=dim_names)
        assert len(ipc_bytes) > 0

        info = inspect_arrow_ipc(ipc_bytes)
        assert info["shape"] == (3, 3)
        assert info["dim_names"] == dim_names

        # Restore from IPC bytes
        restored = from_arrow_ipc(ipc_bytes)
        assert restored.shape == (3, 3)
        assert int(restored[1, 1]) == 50

        # Save and restore from file
        to_arrow_ipc_file(ipc_path, arr, dim_names=dim_names)
        file_restored = from_arrow_ipc_file(ipc_path)
        assert file_restored.shape == (3, 3)
        assert int(file_restored[2, 2]) == 90

        # High-level bridge
        arrow_obj = to_arrow_tensor(arr, dim_names=dim_names)
        back_arr = from_arrow_tensor(arrow_obj)
        assert back_arr.shape == (3, 3)
        assert int(back_arr[0, 2]) == 30

    finally:
        if os.path.exists(ipc_path):
            os.remove(ipc_path)

def test_phase_234_parquet_tensor_columns():
    """Test Phase 234: Parquet multi-dimensional tensor column I/O."""
    with tempfile.NamedTemporaryFile(suffix=".parquet", delete=False) as f:
        pq_path = f.name

    try:
        t_weights = knp.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype="float32")
        t_bias = knp.array([0.1, 0.2, 0.3], dtype="float32")

        save_parquet_tensors(pq_path, {"layer1/weights": t_weights, "layer1/bias": t_bias})

        infos = inspect_parquet_tensors(pq_path)
        assert len(infos) == 2
        names = [inf["name"] for inf in infos]
        assert "layer1/weights" in names
        assert "layer1/bias" in names

        # Read specific tensor column
        w = load_parquet_tensor(pq_path, "layer1/weights")
        assert w.shape == (3, 2)
        assert abs(float(w[2, 1]) - 6.0) < 1e-5

        b = load_parquet_tensor(pq_path, "layer1/bias")
        assert b.shape == (3,)
        assert abs(float(b[1]) - 0.2) < 1e-5

    finally:
        if os.path.exists(pq_path):
            os.remove(pq_path)

def test_phase_235_shared_memory_ring_buffer():
    """Test Phase 235: Shared-memory tensor ring buffer (< 200 ns IPC)."""
    ring_name = "test_shm_ring_py"
    shape = (4, 4)
    ring = create_shared_tensor_ring(ring_name, shape=shape, dtype="float32", capacity=4)

    try:
        assert ring.is_owner
        assert ring.capacity == 4
        assert ring.shape == shape

        arr1 = knp.array([[float(i * 4 + j + 1) for j in range(4)] for i in range(4)], dtype="float32")
        arr2 = knp.array([[float((i * 4 + j + 1) * 2) for j in range(4)] for i in range(4)], dtype="float32")

        # Write first two slots
        assert ring.write(arr1) is True
        assert ring.write_count == 1

        assert ring.write(arr2) is True
        assert ring.write_count == 2

        # Attach consumer
        consumer = attach_shared_tensor_ring(ring_name)
        assert not consumer.is_owner

        read1 = consumer.read(block=True)
        assert read1 is not None
        assert read1.shape == shape
        assert abs(float(read1[0, 0]) - 1.0) < 1e-5
        assert abs(float(read1[3, 3]) - 16.0) < 1e-5
        assert consumer.read_count == 1

        read2 = consumer.read(block=True)
        assert read2 is not None
        assert abs(float(read2[0, 0]) - 2.0) < 1e-5
        assert abs(float(read2[3, 3]) - 32.0) < 1e-5
        assert consumer.read_count == 2

        consumer.close()

    finally:
        ring.close()
