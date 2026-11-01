"""
Unit tests for Phase 309: Direct NVMe Asynchronous Bypass-I/O Streaming Tensors (Track T, TSK-309).
Validates direct synchronous and asynchronous tensor reading/writing, kernel cache bypass (F_NOCACHE),
offset-based reading/writing, hardware queue-depth chunk streaming, and telemetry stats.
"""

import os
import tempfile
import numpy as np
import pytest
import openkl as okl
from openkl import array as ka
from openkl import from_file_direct, to_file_direct, DirectTensorStream


class TestPhase309DirectNVMeIO:

    def setup_method(self):
        self.temp_dir = tempfile.TemporaryDirectory()

    def teardown_method(self):
        self.temp_dir.cleanup()

    def test_direct_io_write_and_read_tensor(self):
        path = os.path.join(self.temp_dir.name, "test_tensor.bin")
        shape = [256, 256]
        np_data = np.random.randn(*shape).astype(np.float32)
        tensor = ka(np_data)

        # Write directly to storage bypassing kernel cache
        ok = to_file_direct(path, tensor, offset=0, bypass_cache=True)
        assert ok is True
        assert os.path.exists(path)
        assert os.path.getsize(path) == 256 * 256 * 4

        # Read directly from storage bypassing kernel cache
        loaded = from_file_direct(path, shape=shape, dtype="float32", offset=0, bypass_cache=True)
        assert loaded is not None
        assert list(loaded.shape) == shape
        assert str(loaded.dtype).lower() == "float32"
        np.testing.assert_allclose(loaded.to_numpy(), np_data, rtol=1e-6, atol=1e-6)

    def test_direct_io_offset_read_write(self):
        path = os.path.join(self.temp_dir.name, "test_offsets.bin")
        shape = [64, 64]
        elem_bytes = 64 * 64 * 4  # 16,384 bytes

        mat1 = np.full(shape, 111.0, dtype=np.float32)
        mat2 = np.full(shape, 222.0, dtype=np.float32)
        mat3 = np.full(shape, 333.0, dtype=np.float32)

        # Write sequentially at exact offsets
        to_file_direct(path, ka(mat1), offset=0, bypass_cache=True)
        to_file_direct(path, ka(mat2), offset=elem_bytes, bypass_cache=True)
        to_file_direct(path, ka(mat3), offset=elem_bytes * 2, bypass_cache=True)

        assert os.path.getsize(path) == elem_bytes * 3

        # Read back at arbitrary offsets
        loaded3 = from_file_direct(path, shape=shape, dtype="float32", offset=elem_bytes * 2, bypass_cache=True)
        loaded1 = from_file_direct(path, shape=shape, dtype="float32", offset=0, bypass_cache=True)
        loaded2 = from_file_direct(path, shape=shape, dtype="float32", offset=elem_bytes, bypass_cache=True)

        np.testing.assert_allclose(loaded1.to_numpy(), mat1)
        np.testing.assert_allclose(loaded2.to_numpy(), mat2)
        np.testing.assert_allclose(loaded3.to_numpy(), mat3)

    def test_direct_tensor_stream_prefetch(self):
        path = os.path.join(self.temp_dir.name, "test_stream.bin")
        chunk_shape = [128, 128]
        num_chunks = 10
        chunk_bytes = 128 * 128 * 4

        # Generate and write 10 sequential chunks
        expected_chunks = []
        for i in range(num_chunks):
            chunk_data = np.full(chunk_shape, float(i + 1), dtype=np.float32)
            expected_chunks.append(chunk_data)
            to_file_direct(path, ka(chunk_data), offset=i * chunk_bytes, bypass_cache=True)

        # Stream with prefetching
        stream = DirectTensorStream(
            path,
            chunk_shape=chunk_shape,
            dtype="float32",
            offset=0,
            queue_depth=4,
            total_chunks=num_chunks,
            bypass_cache=True
        )

        read_chunks = []
        for chunk in stream:
            read_chunks.append(chunk.to_numpy())

        assert len(read_chunks) == num_chunks
        for i in range(num_chunks):
            np.testing.assert_allclose(read_chunks[i], expected_chunks[i])

        stats = stream.get_stats()
        assert stats["total_bytes_read"] == num_chunks * chunk_bytes
        assert stats["read_ops"] >= num_chunks
        assert stats["prefetch_hits"] > 0
        stream.close()

    def test_different_dtypes_direct_io(self):
        # 1. Float64
        path_f64 = os.path.join(self.temp_dir.name, "test_f64.bin")
        data_f64 = np.linspace(-100.0, 100.0, 1024, dtype=np.float64)
        to_file_direct(path_f64, ka(data_f64), bypass_cache=True)
        loaded_f64 = from_file_direct(path_f64, shape=[1024], dtype="float64", bypass_cache=True)
        np.testing.assert_allclose(loaded_f64.to_numpy(), data_f64)

        # 2. Int32
        path_i32 = os.path.join(self.temp_dir.name, "test_i32.bin")
        data_i32 = np.arange(2048, dtype=np.int32)
        to_file_direct(path_i32, ka(data_i32), bypass_cache=True)
        loaded_i32 = from_file_direct(path_i32, shape=[2048], dtype="int32", bypass_cache=True)
        np.testing.assert_array_equal(loaded_i32.to_numpy(), data_i32)

        # 3. Int64
        path_i64 = os.path.join(self.temp_dir.name, "test_i64.bin")
        data_i64 = np.arange(1000, dtype=np.int64) * 1000000000
        to_file_direct(path_i64, ka(data_i64), bypass_cache=True)
        loaded_i64 = from_file_direct(path_i64, shape=[1000], dtype="int64", bypass_cache=True)
        np.testing.assert_array_equal(loaded_i64.to_numpy(), data_i64)

    def test_reader_writer_classes_and_telemetry(self):
        path = os.path.join(self.temp_dir.name, "test_classes.bin")
        opts = okl._openkl.DirectIOOptions()
        opts.bypass_cache = True

        writer = okl._openkl.DirectAsyncTensorWriter(path, opts)
        assert isinstance(writer.is_direct_active, bool)

        tensor = ka(np.ones((100, 100), dtype=np.float32) * 7.5)
        writer.write_tensor(getattr(tensor, "_handle", tensor), 0)
        w_stats = writer.get_stats()
        assert w_stats["total_bytes_written"] == 100 * 100 * 4
        assert w_stats["write_ops"] == 1
        assert w_stats["direct_io_active"] == writer.is_direct_active

        reader = okl._openkl.DirectAsyncTensorReader(path, opts)
        assert isinstance(reader.is_direct_active, bool)
        assert reader.file_size == 100 * 100 * 4

        raw = reader.read_tensor([100, 100], okl._openkl.DataType.Float32, 0)
        loaded = ka(raw)
        np.testing.assert_allclose(loaded.to_numpy(), np.full((100, 100), 7.5, dtype=np.float32))

        r_stats = reader.get_stats()
        assert r_stats["total_bytes_read"] == 100 * 100 * 4
        assert r_stats["read_ops"] == 1
        assert r_stats["direct_io_active"] == reader.is_direct_active
