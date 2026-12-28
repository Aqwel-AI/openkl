"""Owned buffer accounting, lifetime and iterator isolation."""
from concurrent.futures import ThreadPoolExecutor
import gc

import pytest
import openkl as okl
from openkl._openkl import Buffer


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "64", None])
def test_invalid_limits(limit):
    with pytest.raises(ValueError):
        okl.AllocationBudget(limit)


def test_alignment_aliases_and_recovery():
    existing = Buffer(1024)
    with okl.AllocationBudget(128) as budget:
        empty = Buffer(0)
        assert budget.live_bytes == 0
        a = Buffer(65)
        alias = a
        del a
        assert budget.live_bytes == budget.peak_bytes == 128
        with pytest.raises(MemoryError, match="requested 64 bytes, live 128 bytes, limit 128 bytes"):
            Buffer(1)
        assert budget.rejections == 1
        del alias
        b = Buffer(1)
        assert budget.live_bytes == 64
    assert existing.size() == 1024 and empty.size() == 0
    assert budget.live_bytes == 64
    del b
    gc.collect()
    assert budget.live_bytes == 0 and budget.peak_bytes == 128


def test_nested_limits_rollback_and_exit():
    with okl.AllocationBudget(128) as outer:
        a = Buffer(64)
        with okl.AllocationBudget(256) as inner:
            with pytest.raises(MemoryError):
                Buffer(65)
            assert inner.live_bytes == inner.peak_bytes == 0
            b = Buffer(64)
        assert outer.live_bytes == 128
        del a, b
        with pytest.raises(MemoryError):
            with okl.AllocationBudget(1):
                Buffer(1)
        assert outer.live_bytes == 0
    assert Buffer(256).size() == 256


def test_thread_scope_and_cross_thread_destruction():
    with ThreadPoolExecutor(max_workers=1) as pool, okl.AllocationBudget(64) as budget:
        held = [Buffer(1)]
        assert pool.submit(lambda: Buffer(256).size()).result() == 256
        pool.submit(held.clear).result()
        assert budget.live_bytes == 0


def test_native_live_outputs_and_consumer_isolation():
    plan = okl.DataFrame({"x": list(range(24))}).lazy()
    def stream():
        return plan.collect_batches(engine="native", batch_size=8, memory_budget_bytes=64)
    it = stream()
    first = next(it)
    assert Buffer(4096).size() == 4096
    with pytest.raises(MemoryError):
        next(it)
    assert first["x"].to_list() == list(range(8))
    it = stream()
    for i in range(3):
        batch = next(it)
        assert batch["x"].to_list() == list(range(i * 8, i * 8 + 8))
        del batch
    it.close()
    assert Buffer(4096).size() == 4096


def test_intermediate_failure_releases_buffers():
    plan = okl.DataFrame({"x": list(range(32))}).lazy().select((okl.col("x") + 1).alias("y"))
    with okl.AllocationBudget(64) as budget:
        with pytest.raises(MemoryError):
            next(plan.collect_batches(engine="native", batch_size=8))
        gc.collect()
        assert budget.live_bytes == 0
        assert budget.rejections == 1
        assert budget.peak_bytes == 64


def test_native_peak_is_independent_of_input_length():
    import numpy as np
    peaks = []
    for n in (4096, 65536):
        frame = okl.DataFrame({"x": np.arange(n, dtype=np.int64)}, device="cpu")
        plan = frame.lazy().filter(okl.col("x") >= 0).select((okl.col("x") + 1).alias("y"))
        with okl.AllocationBudget(65536) as budget:
            total = sum(int(b["y"].to_numpy().sum()) for b in
                        plan.collect_batches(engine="native", batch_size=1024))
        assert total == n * (n + 1) // 2
        assert budget.live_bytes == 0
        peaks.append(budget.peak_bytes)
    assert 0 < peaks[0] == peaks[1] <= 65536
    with pytest.raises(MemoryError):
        list(plan.collect_batches(engine="native", batch_size=1024,
                                  memory_budget_bytes=peaks[0] - 1))


def test_large_filter_accounts_for_all_output_columns():
    import numpy as np
    values = np.arange(50000, dtype=np.int64)
    frame = okl.DataFrame({"x": values, "y": values}, device="cpu")
    mask = frame["x"] >= 0
    with okl.AllocationBudget(values.nbytes) as budget:
        with pytest.raises(MemoryError):
            frame.filter(mask)
    assert budget.live_bytes == 0
    assert budget.rejections == 1
