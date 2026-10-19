import time
import pytest
import openkl as okl
from openkl import array as ka, klarray as kla, numpy as knp

def test_stream_creation_and_properties():
    s_cpu = okl.Stream("cpu")
    assert s_cpu.device.lower() == "cpu"
    assert s_cpu.stream_id > 0
    assert s_cpu.query() is True

    gpu_name = "metal" if okl._openkl.is_metal_available() else "cpu"
    s_gpu = okl.Stream(gpu_name)
    assert s_gpu.device.lower() in ("metal", "cuda", "cpu")
    assert s_gpu.stream_id > 0

def test_stream_launch_and_synchronize():
    s = okl.Stream("cpu")
    results = []

    def task():
        time.sleep(0.01)
        results.append(42)

    s.launch(task)
    assert len(results) == 0 or len(results) == 1
    s.synchronize()
    assert len(results) == 1
    assert results[0] == 42
    assert s.query() is True

def test_event_record_and_synchronize():
    s = okl.Stream("cpu")
    e_start = okl.Event("cpu")
    e_end = okl.Event("cpu")

    data = []

    e_start.record(s)
    s.launch(lambda: data.append(sum(range(50_000))))
    e_end.record(s)

    e_end.synchronize()
    assert e_start.query() is True
    assert e_end.query() is True
    assert len(data) == 1

    elapsed_ms = e_start.elapsed_time(e_end)
    assert elapsed_ms >= 0.0

def test_multistream_concurrent_pipelining():
    s1 = okl.Stream("cpu")
    s2 = okl.Stream("cpu")

    order = []

    # Stream 1 performs computation A
    def task1():
        time.sleep(0.02)
        order.append("s1")

    # Stream 2 performs computation B
    def task2():
        time.sleep(0.02)
        order.append("s2")

    t0 = time.perf_counter()
    s1.launch(task1)
    s2.launch(task2)

    s1.synchronize()
    s2.synchronize()
    elapsed = time.perf_counter() - t0

    assert len(order) == 2
    # In parallel, total elapsed should be close to ~0.02s rather than serialized ~0.04s
    assert elapsed < 0.038, f"Pipelined streams took {elapsed}s, expected parallel execution < 0.038s"

def test_stream_context_manager():
    s = okl.Stream("cpu")
    assert okl.current_stream().stream_id != s.stream_id
    with s:
        assert okl.current_stream().stream_id == s.stream_id
    assert okl.current_stream().stream_id != s.stream_id
