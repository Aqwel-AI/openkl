"""
Unit tests for Phase 308: Zero-Copy POSIX Shared Memory Ring-Buffer Tensor IPC (Track T, TSK-308).
Validates lock-free ring-buffer queues over POSIX shared memory, zero-copy producer acquisition,
zero-copy consumer views, context management, and multi-process high-throughput streaming.
"""

import time
import multiprocessing as mp
import numpy as np
import pytest
import openkl as okl
from openkl import array as ka
from openkl.ipc import SharedTensorQueue, RingQueue

QUEUE_NAME_BASIC = "openkl_test_shm_basic"
QUEUE_NAME_CTX = "openkl_test_shm_ctx"
QUEUE_NAME_MP = "openkl_test_shm_mp"
QUEUE_NAME_CONCUR = "openkl_test_shm_concur"

class TestPhase308ShmRingIPC:

    def teardown_method(self):
        for name in [QUEUE_NAME_BASIC, QUEUE_NAME_CTX, QUEUE_NAME_MP, QUEUE_NAME_CONCUR]:
            try:
                q = SharedTensorQueue.attach(name, timeout_ms=50)
                q.unlink()
                q.close()
            except Exception:
                pass

    def test_shm_ring_buffer_create_and_basic_push_pop(self):
        shape = [64, 64]
        q = SharedTensorQueue(name=QUEUE_NAME_BASIC, shape=shape, dtype="float32", capacity=4, create=True)
        assert q.capacity == 4
        assert q.shape == shape
        assert q.empty() is True
        assert q.full() is False
        assert q.qsize() == 0

        # Push 3 tensors
        np.random.seed(42)
        mats = [np.random.randn(*shape).astype(np.float32) for _ in range(3)]
        for mat in mats:
            assert q.put(mat) is True

        assert q.qsize() == 3
        assert q.empty() is False

        # Pop 3 tensors
        for expected in mats:
            received = q.get(block=True, timeout=1.0)
            assert received is not None
            np.testing.assert_allclose(received.to_numpy(), expected, rtol=1e-6, atol=1e-6)

        assert q.empty() is True
        assert q.qsize() == 0

        q.unlink()
        q.close()

    def test_zero_copy_pop_and_acquire_write(self):
        shape = [128, 128]
        q = SharedTensorQueue(name=QUEUE_NAME_BASIC, shape=shape, dtype="float32", capacity=4, create=True)

        # 1. True zero-copy producer write
        slot_view, slot_idx = q.acquire_write(block=True, timeout=1.0)
        assert slot_view is not None
        assert slot_view.data_ptr != 0  # Valid pointer
        # Populate values in the slot view
        slot_view.to_numpy()[:] = 42.5
        q.commit_write(slot_idx)

        assert q.qsize() == 1

        # 2. True zero-copy consumer view directly over shared memory
        pop_view = q.get(block=True, timeout=1.0, zero_copy=True)
        assert pop_view is not None
        np.testing.assert_allclose(pop_view.to_numpy(), np.full((128, 128), 42.5, dtype=np.float32))

        q.unlink()
        q.close()

    def test_ring_queue_context_manager(self):
        shape = [32]
        with RingQueue(name=QUEUE_NAME_CTX, shape=shape, dtype="float32", capacity=8, unlink_on_exit=True) as q:
            assert q.capacity == 8
            assert q.name == QUEUE_NAME_CTX
            vec = ka.ones(shape, dtype="float32") * 99.0
            assert q.put(vec) is True
            assert q.qsize() == 1

            retrieved = q.get(block=True, timeout=1.0)
            assert retrieved is not None
            np.testing.assert_allclose(retrieved.to_numpy(), np.full(shape, 99.0, dtype=np.float32))

    def test_ring_buffer_full_and_empty_blocking_timeouts(self):
        shape = [16]
        with RingQueue(name=QUEUE_NAME_BASIC, shape=shape, dtype="float32", capacity=2, unlink_on_exit=True) as q:
            t1 = ka.ones(shape) * 1.0
            t2 = ka.ones(shape) * 2.0
            t3 = ka.ones(shape) * 3.0

            # Fill capacity (2 items)
            assert q.put(t1, block=False) is True
            assert q.put(t2, block=False) is True
            assert q.full() is True

            # Non-blocking put on full queue must return False immediately
            assert q.put(t3, block=False) is False

            # Timeout put on full queue
            t0 = time.perf_counter()
            assert q.put(t3, block=True, timeout=0.05) is False
            elapsed = time.perf_counter() - t0
            assert elapsed >= 0.04  # Waited around 50ms

            # Pop one
            r1 = q.get(block=False)
            assert r1 is not None
            assert q.full() is False

            # Now put succeeds
            assert q.put(t3, block=False) is True

            # Pop remaining
            _ = q.get(block=False)
            _ = q.get(block=False)
            assert q.empty() is True

            # Non-blocking get on empty queue must return None
            assert q.get(block=False) is None

            # Timeout get on empty queue
            t0 = time.perf_counter()
            assert q.get(block=True, timeout=0.05) is None
            elapsed = time.perf_counter() - t0
            assert elapsed >= 0.04


def _producer_proc(queue_name: str, count: int, shape: tuple):
    import openkl as okl
    from openkl.ipc import SharedTensorQueue
    q = SharedTensorQueue.attach(queue_name, timeout_ms=5000)
    for i in range(count):
        arr = np.full(shape, float(i), dtype=np.float32)
        q.put(arr, block=True, timeout=5.0)
    q.close()

def _consumer_proc(queue_name: str, count: int, shape: tuple, res_list):
    import openkl as okl
    from openkl.ipc import SharedTensorQueue
    q = SharedTensorQueue.attach(queue_name, timeout_ms=5000)
    received_count = 0
    all_ok = True
    for expected_idx in range(count):
        tensor = q.get(block=True, timeout=5.0)
        if tensor is None:
            all_ok = False
            break
        # Check first element matches index
        val = tensor[0, 0].item() if len(shape) > 1 else tensor[0].item()
        if abs(val - float(expected_idx)) > 1e-4:
            all_ok = False
            break
        received_count += 1
    q.close()
    res_list.append((received_count, all_ok))


class TestPhase308MultiProcessIPC:

    def test_multi_process_producer_consumer_streaming(self):
        shape = (64, 64)
        count = 1000

        # Creator process opens queue
        q = SharedTensorQueue(name=QUEUE_NAME_MP, shape=shape, dtype="float32", capacity=32, create=True)

        manager = mp.Manager()
        consumer_res = manager.list()

        p_prod = mp.Process(target=_producer_proc, args=(QUEUE_NAME_MP, count, shape))
        p_cons = mp.Process(target=_consumer_proc, args=(QUEUE_NAME_MP, count, shape, consumer_res))

        t0 = time.perf_counter()
        p_cons.start()
        p_prod.start()

        p_prod.join(timeout=10.0)
        p_cons.join(timeout=10.0)
        total_time_s = time.perf_counter() - t0

        assert p_prod.exitcode == 0
        assert p_cons.exitcode == 0
        assert len(consumer_res) == 1

        rec_count, ok = consumer_res[0]
        assert rec_count == count
        assert ok is True

        # Calculate IPC transfer metrics
        latency_us = (total_time_s / count) * 1_000_000.0
        bytes_transferred = count * (64 * 64 * 4)
        throughput_mb_s = (bytes_transferred / (1024 * 1024)) / total_time_s

        print(f"\n  [Multi-Process IPC] {count} tensors transferred in {total_time_s*1000:.2f} ms")
        print(f"  -> Average IPC Transfer Latency: {latency_us:.2f} µs per tensor")
        print(f"  -> Inter-Process Throughput:      {throughput_mb_s:.2f} MB/s")

        stats = q.get_stats()
        assert stats["total_writes"] == count
        assert stats["total_reads"] == count

        q.unlink()
        q.close()
