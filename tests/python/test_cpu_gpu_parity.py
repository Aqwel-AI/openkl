"""Public API conformance; native execution claims require profiler evidence."""
import numpy as np
import pytest
import openkl as okl


@pytest.fixture(params=["cpu", "metal", "cuda", "hip"])
def backend(request):
    name = request.param
    if name == "metal" and not okl.is_metal_available():
        pytest.skip("Metal device unavailable")
    if name == "cuda" and not okl.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    if name == "hip" and not okl.is_hip_available():
        pytest.skip("HIP device unavailable")
    return name


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int64"])
def test_public_array_shapes_and_layouts(backend, dtype):
    a = np.arange(24, dtype=dtype).reshape(4, 6)
    b = np.arange(6, dtype=dtype).reshape(1, 6)
    x = okl.array(a, dtype=dtype, device=backend)
    y = okl.array(b, dtype=dtype, device=backend)
    np.testing.assert_array_equal((x + y).to_numpy(), a + b)
    np.testing.assert_array_equal((x[:, ::2] + x[:, ::2]).to_numpy(), a[:, ::2] * 2)
    empty = okl.array(np.empty((0, 3), dtype=dtype), dtype=dtype, device=backend)
    assert (empty + empty).to_numpy().shape == (0, 3)


def test_public_float32_arithmetic_records_actual_backend(backend):
    values = np.arange(1025, dtype=np.float32) / 8
    x = okl.array(values, dtype="float32", device=backend)
    with okl.profile() as session:
        result = x + x
    np.testing.assert_array_equal(result.to_numpy(), values * 2)
    assert any(event["device"].lower() == backend for event in session.events())


def test_public_rectangular_matmul(backend):
    a = np.arange(6, dtype=np.float32).reshape(2, 3)
    b = np.arange(6, dtype=np.float32).reshape(3, 2)
    x = okl.array(a, dtype="float32", device=backend)
    y = okl.array(b, dtype="float32", device=backend)
    np.testing.assert_allclose((x @ y).to_numpy(), a @ b, rtol=2e-5, atol=1e-5)


@pytest.mark.parametrize("shape", [(2, 0, 3), (0, 3, 2), (2, 3, 0)])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_public_empty_matrix_dimensions(backend, shape, dtype):
    m, k, n = shape
    a = np.empty((m, k), dtype=dtype)
    b = np.empty((k, n), dtype=dtype)
    x = okl.array(a, dtype=dtype, device=backend)
    y = okl.array(b, dtype=dtype, device=backend)
    result = (x @ y).to_numpy()
    assert result.shape == (m, n)
    np.testing.assert_array_equal(result, a @ b)


def test_stream_python_failure_reaches_synchronize():
    stream = okl.Stream("cpu")

    def fail():
        raise ValueError("parity-test failure")

    stream.launch(fail)
    with pytest.raises(RuntimeError, match="parity-test failure"):
        stream.synchronize()


def test_reduction_configuration_restored():
    threads = okl.get_reduction_threads()
    try:
        okl.set_reduction_threads(1)
        assert okl.get_reduction_threads() == 1
        with pytest.raises(ValueError):
            okl.set_reduction_threads(0)
    finally:
        okl.set_reduction_threads(threads)


@pytest.mark.skipif(not okl.is_metal_available(), reason="Metal device unavailable")
def test_metal_batch_host_read_and_cross_stream_dependency():
    values = np.arange(4099, dtype=np.float32) / 8
    a = okl.array(values, dtype="float32", device="metal")
    first, second = okl.Stream("metal"), okl.Stream("metal")
    with first.batch():
        b = a + a
        c = b * a
        assert not first.query()  # The command buffer is deliberately uncommitted.
    with second.batch():
        d = c + a  # GPU-side event dependency on the producer command buffer.
    np.testing.assert_allclose(d.to_numpy(), values * values * 2 + values, rtol=2e-5)
    first.synchronize()
    second.synchronize()


@pytest.mark.skipif(not okl.is_metal_available(), reason="Metal device unavailable")
def test_metal_batch_temporaries_exception_and_read_inside_scope():
    import gc
    a = okl.array(np.ones(4099, dtype=np.float32), dtype="float32", device="metal")
    stream = okl.Stream("metal")
    with stream.batch():
        b = (a + a) * a
        gc.collect()
        np.testing.assert_array_equal(b.to_numpy(), np.full(4099, 2, dtype=np.float32))
        c = b + a  # A host read flushed the first command; this creates another.
    np.testing.assert_array_equal(c.to_numpy(), np.full(4099, 3, dtype=np.float32))
    with pytest.raises(ValueError, match="batch-body"):
        with stream.batch():
            d = a + a
            raise ValueError("batch-body")
    stream.synchronize()
    np.testing.assert_array_equal(d.to_numpy(), np.full(4099, 2, dtype=np.float32))


@pytest.mark.skipif(not okl.is_metal_available(), reason="Metal device unavailable")
def test_metal_batch_gpu_profile():
    a = okl.array(np.ones(4099, dtype=np.float32), dtype="float32", device="metal")
    stream = okl.Stream("metal")
    with okl.profile() as session:
        with stream.batch():
            b = a + a
            c = b * a
        stream.synchronize()
    batches = [e for e in session.events() if e["op_name"] == "metal_batch"]
    assert len(batches) == 1
    assert batches[0]["operation_count"] == 2
    assert batches[0]["batch_id"] > 0
    assert batches[0]["device_duration_ns"] is not None
    assert batches[0]["device_end_ns"] >= batches[0]["device_start_ns"]
    np.testing.assert_array_equal(c.to_numpy(), np.full(4099, 2, dtype=np.float32))
