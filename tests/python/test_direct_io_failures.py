import numpy as np
import pytest
import openkl as okl


@pytest.mark.parametrize("bypass", [False, True])
def test_unaligned_offsets_and_lengths_roundtrip(tmp_path, bypass):
    path = str(tmp_path / "unaligned.bin")
    values = np.arange(37, dtype=np.float32) * 0.25
    tensor = okl.array(values, dtype="float32", device="cpu")
    assert okl.to_file_direct(path, tensor, offset=3, bypass_cache=bypass)
    actual = okl.from_file_direct(path, shape=[37], dtype="float32", offset=3, bypass_cache=bypass)
    np.testing.assert_array_equal(actual.to_numpy(), values)


@pytest.mark.parametrize("bypass", [False, True])
def test_truncated_read_raises_instead_of_returning_uninitialized_memory(tmp_path, bypass):
    path = tmp_path / "short.bin"
    path.write_bytes(b"\0" * 8)
    with pytest.raises(RuntimeError, match="end of file"):
        okl.from_file_direct(str(path), shape=[10], dtype="float32", bypass_cache=bypass)


def test_prefetch_error_reaches_consumer(tmp_path):
    path = tmp_path / "short-stream.bin"
    path.write_bytes(np.arange(4, dtype=np.float32).tobytes())
    stream = okl.DirectTensorStream(str(path), chunk_shape=[4], dtype="float32", total_chunks=2, bypass_cache=False)
    try:
        np.testing.assert_array_equal(next(stream).to_numpy(), np.arange(4, dtype=np.float32))
        with pytest.raises(RuntimeError, match="end of file"):
            next(stream)
    finally:
        stream.close()
