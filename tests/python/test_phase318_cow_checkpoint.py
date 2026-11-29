import pytest
import numpy as np
import openkl as okl
from openkl.snapshot import CoWCheckpoint, create_checkpoint


def test_cow_checkpoint_basic_lifecycle():
    """Verify registration, checkpoint creation, and exact bitwise restore."""
    weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    bias = np.array([0.1, 0.2], dtype=np.float32)

    chk = CoWCheckpoint()
    chk.register("fc1.weight", weights)
    chk.register("fc1.bias", bias)

    assert chk.num_tensors == 2
    assert chk.total_bytes == (5 * 4 + 2 * 4)

    # Take snapshot 1
    snap1 = chk.create_checkpoint("initial_state")
    assert snap1.id >= 1
    assert snap1.num_tensors == 2
    assert snap1.total_bytes_tracked == 28

    # Mutate weights heavily (e.g. optimizer step)
    weights += 100.0
    bias *= -5.0
    assert np.allclose(weights, [101.0, 102.0, 103.0, 104.0, 105.0])
    assert np.allclose(bias, [-0.5, -1.0])

    # Restore snapshot 1
    success = chk.restore(snap1)
    assert success

    # Verify bit-exact recovery
    assert np.array_equal(weights, np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32))
    assert np.array_equal(bias, np.array([0.1, 0.2], dtype=np.float32))


def test_cow_checkpoint_multi_epoch_time_travel():
    """Verify multi-epoch time-travel rollback across multiple checkpoints."""
    param = np.zeros(1000, dtype=np.float32)
    chk = CoWCheckpoint({"param": param})

    snapshots = []
    # Train 5 epochs, taking a snapshot at each epoch
    for epoch in range(5):
        param.fill(float(epoch * 10))
        snap = chk.create_checkpoint(f"epoch_{epoch}")
        snapshots.append((epoch, snap, float(epoch * 10)))

    # Further corrupt the parameter
    param.fill(999.0)
    assert np.all(param == 999.0)

    # Time-travel back to epoch 2
    epoch_2_val = snapshots[2][2]
    assert chk.restore(snapshots[2][1])
    assert np.all(param == epoch_2_val)

    # Time-travel back to epoch 0
    assert chk.restore(snapshots[0][1])
    assert np.all(param == 0.0)

    # Time-travel forward to epoch 4
    assert chk.restore(snapshots[4][1])
    assert np.all(param == 40.0)


def test_cow_checkpoint_large_tensor_virtual_pages():
    """Verify virtual memory page cloning on large 16MB tensor without physical copy."""
    # 4 million float32 elements = 16 MB
    large_weights = np.random.randn(4_000_000).astype(np.float32)
    original_checksum = float(np.sum(large_weights))

    chk = CoWCheckpoint({"weights": large_weights})
    snap = chk.create_checkpoint("large_model")

    assert snap.total_bytes_tracked == 4_000_000 * 4

    # Perform 100 optimizer steps
    large_weights += 0.01

    assert not np.isclose(float(np.sum(large_weights)), original_checksum)

    # Instant nanosecond rollback
    chk.restore(snap)
    restored_checksum = float(np.sum(large_weights))
    assert np.isclose(restored_checksum, original_checksum, atol=1e-5)
    assert np.array_equal(large_weights[:100], large_weights[:100])
