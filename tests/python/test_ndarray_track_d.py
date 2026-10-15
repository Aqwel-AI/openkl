import pytest
import math
import numpy as np
import openkl as okl
import openkl.numpy as knp
from openkl.ndarray import NDArray
import openkl.nn as nn
import openkl.losses as losses
from openkl.distributed import (
    DeviceMesh,
    Placement,
    Shard,
    Replicate,
    Partial,
    DTensor,
    distribute_tensor,
    all_reduce,
    all_gather,
    reduce_scatter,
    broadcast,
    send,
    recv,
    ColumnParallelLinear,
    RowParallelLinear,
    TensorParallelMLP,
    PipelineStage,
    PipelineParallel,
    FSDP,
)

# --------------------------------------------------------------------------
# Test 1: DeviceMesh 1D & 2D Topologies & Coordinate Mapping (Phase 211)
# --------------------------------------------------------------------------
def test_device_mesh_1d_and_2d_topologies():
    # 1. 1D Mesh Topology
    mesh1d = DeviceMesh([4], [0, 1, 2, 3])
    assert mesh1d.size == 4
    assert mesh1d.ndim == 1
    assert mesh1d.shape == (4,)
    assert mesh1d.device_ids == (0, 1, 2, 3)
    assert mesh1d.get_coords(2) == (2,)
    assert mesh1d.get_device_id([3]) == 3

    # 2. 2D Mesh Topology (dp x tp)
    mesh2d = DeviceMesh([2, 3], [10, 11, 12, 13, 14, 15], ["dp", "tp"])
    assert mesh2d.size == 6
    assert mesh2d.ndim == 2
    assert mesh2d.shape == (2, 3)
    assert mesh2d.mesh_dim_names == ("dp", "tp")
    assert mesh2d.dim_size(0) == 2
    assert mesh2d.dim_size("dp") == 2
    assert mesh2d.dim_size(1) == 3
    assert mesh2d.dim_size("tp") == 3

    # Coordinate mapping: device 14 is at row 1, col 1
    assert mesh2d.get_coords(14) == (1, 1)
    assert mesh2d.get_device_id([1, 2]) == 15

    # Sub-mesh dimension device slicing
    dp_slice_0 = mesh2d.get_dim_device_ids(0, 0)
    assert dp_slice_0 == [10, 11, 12]
    dp_slice_1 = mesh2d.get_dim_device_ids(0, 1)
    assert dp_slice_1 == [13, 14, 15]

    tp_slice_0 = mesh2d.get_dim_device_ids(1, 0)
    assert tp_slice_0 == [10, 13]
    tp_slice_2 = mesh2d.get_dim_device_ids(1, 2)
    assert tp_slice_2 == [12, 15]

# --------------------------------------------------------------------------
# Test 2: DTensor 1D Sharding, Placements & Full Tensor Roundtrip (Phase 211)
# --------------------------------------------------------------------------
def test_dtensor_sharding_and_gather_roundtrip():
    mesh = DeviceMesh([2], [0, 1])

    # 1. Shard along dimension 0: (8, 4) split into two (4, 4) shards
    orig_np = np.arange(32, dtype=np.float32).reshape(8, 4)
    orig_arr = knp.array(orig_np)

    dt0 = distribute_tensor(orig_arr, mesh, [Shard(0)])
    assert dt0.shape == (8, 4)
    assert dt0.placements[0].is_sharded
    assert dt0.placements[0].shard_axis == 0
    assert dt0.to_local(0).shape == (4, 4)
    assert dt0.to_local(1).shape == (4, 4)

    # Verify local shard slices
    np.testing.assert_array_equal(dt0.to_local(0).to_numpy(), orig_np[:4, :])
    np.testing.assert_array_equal(dt0.to_local(1).to_numpy(), orig_np[4:, :])

    # Full tensor gather roundtrip
    full0 = dt0.full_tensor()
    assert full0.shape == (8, 4)
    np.testing.assert_array_equal(full0.to_numpy(), orig_np)

    # 2. Shard along dimension 1: (4, 8) split into two (4, 4) shards
    orig_np2 = np.arange(32, dtype=np.float32).reshape(4, 8)
    orig_arr2 = knp.array(orig_np2)

    dt1 = distribute_tensor(orig_arr2, mesh, [Shard(1)])
    assert dt1.shape == (4, 8)
    assert dt1.to_local(0).shape == (4, 4)
    assert dt1.to_local(1).shape == (4, 4)
    np.testing.assert_array_equal(dt1.to_local(0).to_numpy(), orig_np2[:, :4])
    np.testing.assert_array_equal(dt1.to_local(1).to_numpy(), orig_np2[:, 4:])

    full1 = dt1.full_tensor()
    assert full1.shape == (4, 8)
    np.testing.assert_array_equal(full1.to_numpy(), orig_np2)

    # 3. Replicate placement
    dt_rep = distribute_tensor(orig_arr, mesh, [Replicate()])
    assert dt_rep.placements[0].is_replicated
    np.testing.assert_array_equal(dt_rep.to_local(0).to_numpy(), orig_np)
    np.testing.assert_array_equal(dt_rep.to_local(1).to_numpy(), orig_np)
    np.testing.assert_array_equal(dt_rep.full_tensor().to_numpy(), orig_np)

# --------------------------------------------------------------------------
# Test 3: DTensor 2D Mesh Sharding [Shard(0), Shard(1)] (Phase 211)
# --------------------------------------------------------------------------
def test_dtensor_2d_mesh_dp_tp():
    # 2x2 grid (4 devices): DP=2, TP=2
    mesh2d = DeviceMesh([2, 2], [0, 1, 2, 3], ["dp", "tp"])
    orig_np = np.arange(64, dtype=np.float32).reshape(8, 8)
    orig_arr = knp.array(orig_np)

    # Shard axis 0 across DP (outer), Shard axis 1 across TP (inner)
    dt2d = distribute_tensor(orig_arr, mesh2d, [Shard(0), Shard(1)])
    assert dt2d.shape == (8, 8)

    # Each device holds a (4, 4) quadrant
    for dev in range(4):
        assert dt2d.to_local(dev).shape == (4, 4)

    # Quadrant 0: [0:4, 0:4] -> dev 0
    np.testing.assert_array_equal(dt2d.to_local(0).to_numpy(), orig_np[0:4, 0:4])
    # Quadrant 1: [0:4, 4:8] -> dev 1
    np.testing.assert_array_equal(dt2d.to_local(1).to_numpy(), orig_np[0:4, 4:8])
    # Quadrant 2: [4:8, 0:4] -> dev 2
    np.testing.assert_array_equal(dt2d.to_local(2).to_numpy(), orig_np[4:8, 0:4])
    # Quadrant 3: [4:8, 4:8] -> dev 3
    np.testing.assert_array_equal(dt2d.to_local(3).to_numpy(), orig_np[4:8, 4:8])

    # 2D gather roundtrip
    reconstructed = dt2d.full_tensor()
    assert reconstructed.shape == (8, 8)
    np.testing.assert_array_equal(reconstructed.to_numpy(), orig_np)

# --------------------------------------------------------------------------
# Test 4: Collective AllReduce (Phase 212)
# --------------------------------------------------------------------------
def test_collectives_all_reduce():
    t1_np = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    t2_np = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)

    t1 = knp.array(t1_np)
    t2 = knp.array(t2_np)

    # 1. AllReduce Sum
    reduced_sum = all_reduce([t1, t2], op="sum")
    expected_sum = t1_np + t2_np
    np.testing.assert_array_equal(reduced_sum[0].to_numpy(), expected_sum)
    np.testing.assert_array_equal(reduced_sum[1].to_numpy(), expected_sum)

    # 2. AllReduce Avg
    reduced_avg = all_reduce([t1, t2], op="avg")
    expected_avg = (t1_np + t2_np) / 2.0
    np.testing.assert_array_equal(reduced_avg[0].to_numpy(), expected_avg)
    np.testing.assert_array_equal(reduced_avg[1].to_numpy(), expected_avg)

    # 3. AllReduce DTensor with Partial Placement
    mesh = DeviceMesh([2], [0, 1])
    partial_dt = DTensor((2, 2), "float32", mesh, [Partial("sum")], {0: t1, 1: t2})
    full_from_partial = partial_dt.full_tensor()
    np.testing.assert_array_equal(full_from_partial.to_numpy(), expected_sum)

    all_red_dt = all_reduce(partial_dt, op="sum")
    assert all_red_dt.placements[0].is_replicated
    np.testing.assert_array_equal(all_red_dt.to_local(0).to_numpy(), expected_sum)
    np.testing.assert_array_equal(all_red_dt.to_local(1).to_numpy(), expected_sum)

# --------------------------------------------------------------------------
# Test 5: AllGather, ReduceScatter, Broadcast & P2P (Phase 212)
# --------------------------------------------------------------------------
def test_collectives_all_gather_and_reduce_scatter():
    s1_np = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    s2_np = np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32)

    s1 = knp.array(s1_np)
    s2 = knp.array(s2_np)

    # 1. AllGather along axis 0
    gathered = all_gather([s1, s2], axis=0)
    expected_gather = np.concatenate([s1_np, s2_np], axis=0)
    assert len(gathered) == 2
    np.testing.assert_array_equal(gathered[0].to_numpy(), expected_gather)
    np.testing.assert_array_equal(gathered[1].to_numpy(), expected_gather)

    # 2. ReduceScatter along axis 0
    full1_np = np.arange(16, dtype=np.float32).reshape(4, 4)
    full2_np = np.full((4, 4), 10.0, dtype=np.float32)

    scattered = reduce_scatter([knp.array(full1_np), knp.array(full2_np)], op="sum", axis=0)
    assert len(scattered) == 2
    expected_total = full1_np + full2_np
    np.testing.assert_array_equal(scattered[0].to_numpy(), expected_total[:2, :])
    np.testing.assert_array_equal(scattered[1].to_numpy(), expected_total[2:, :])

    # 3. Broadcast
    root_val = knp.array([[100.0, 200.0]], dtype="float32")
    bcast_shards = broadcast(root_val, root_device=0, world_size=3)
    assert len(bcast_shards) == 3
    for b in bcast_shards:
        np.testing.assert_array_equal(b.to_numpy(), [[100.0, 200.0]])

    # 4. Point-to-Point Send & Recv
    msg = knp.array([42.0, 99.0], dtype="float32")
    send(msg, dst_device=1, src_device=0)
    recvd = recv(src_device=0, dst_device=1)
    np.testing.assert_array_equal(recvd.to_numpy(), [42.0, 99.0])

# --------------------------------------------------------------------------
# Test 6: DTensor SPMD Element-Wise Arithmetic (Phase 211)
# --------------------------------------------------------------------------
def test_dtensor_spmd_elementwise_arithmetic():
    mesh = DeviceMesh([2], [0, 1])

    x_np = np.arange(16, dtype=np.float32).reshape(4, 4)
    y_np = np.full((4, 4), 5.0, dtype=np.float32)

    dt_x = distribute_tensor(knp.array(x_np), mesh, [Shard(0)])
    dt_y = distribute_tensor(knp.array(y_np), mesh, [Shard(0)])

    # SPMD Add
    dt_add = dt_x + dt_y
    np.testing.assert_array_equal(dt_add.full_tensor().to_numpy(), x_np + y_np)

    # SPMD Sub
    dt_sub = dt_x - dt_y
    np.testing.assert_array_equal(dt_sub.full_tensor().to_numpy(), x_np - y_np)

    # SPMD Mul
    dt_mul = dt_x * dt_y
    np.testing.assert_array_equal(dt_mul.full_tensor().to_numpy(), x_np * y_np)

    # SPMD Div by scalar
    dt_div = dt_x / 2.0
    np.testing.assert_array_equal(dt_div.full_tensor().to_numpy(), x_np / 2.0)

# --------------------------------------------------------------------------
# Test 7: DTensor Dynamic Placement Redistribution (Phase 211)
# --------------------------------------------------------------------------
def test_dtensor_redistribution():
    mesh = DeviceMesh([2], [0, 1])
    orig_np = np.arange(16, dtype=np.float32).reshape(4, 4)

    # Start with Shard(0)
    dt = distribute_tensor(knp.array(orig_np), mesh, [Shard(0)])
    assert dt.to_local(0).shape == (2, 4)

    # Redistribute to Replicate()
    dt_rep = dt.redistribute(mesh, [Replicate()])
    assert dt_rep.to_local(0).shape == (4, 4)
    assert dt_rep.to_local(1).shape == (4, 4)
    np.testing.assert_array_equal(dt_rep.to_local(0).to_numpy(), orig_np)
    np.testing.assert_array_equal(dt_rep.to_local(1).to_numpy(), orig_np)

    # Redistribute from Replicate() to Shard(1)
    dt_shard1 = dt_rep.redistribute(mesh, [Shard(1)])
    assert dt_shard1.to_local(0).shape == (4, 2)
    assert dt_shard1.to_local(1).shape == (4, 2)
    np.testing.assert_array_equal(dt_shard1.to_local(0).to_numpy(), orig_np[:, :2])
    np.testing.assert_array_equal(dt_shard1.to_local(1).to_numpy(), orig_np[:, 2:])

# --------------------------------------------------------------------------
# Test 8: Megatron ColumnParallelLinear (Phase 213)
# --------------------------------------------------------------------------
def test_column_parallel_linear():
    mesh = DeviceMesh([2], [0, 1])

    # 1. Gather output = True (concatenates split channels via AllGather)
    col_layer = ColumnParallelLinear(in_features=8, out_features=16, bias=True, mesh=mesh, gather_output=True)
    x = knp.ones((4, 8), dtype="float32")
    out = col_layer(x)
    assert isinstance(out, NDArray)
    assert out.shape == (4, 16)

    # 2. Gather output = False (keeps output sharded as DTensor across TP mesh)
    col_sharded = ColumnParallelLinear(in_features=8, out_features=16, bias=True, mesh=mesh, gather_output=False)
    out_dt = col_sharded(x)
    assert isinstance(out_dt, DTensor)
    assert out_dt.shape == (4, 16)
    assert out_dt.to_local(0).shape == (4, 8)
    assert out_dt.to_local(1).shape == (4, 8)

# --------------------------------------------------------------------------
# Test 9: Megatron RowParallelLinear (Phase 213)
# --------------------------------------------------------------------------
def test_row_parallel_linear():
    mesh = DeviceMesh([2], [0, 1])

    row_layer = RowParallelLinear(in_features=16, out_features=8, bias=True, mesh=mesh, input_is_parallel=False)
    x = knp.ones((4, 16), dtype="float32")
    out = row_layer(x)
    assert isinstance(out, NDArray)
    assert out.shape == (4, 8)

# --------------------------------------------------------------------------
# Test 10: End-to-End Megatron TensorParallelMLP Numerical Parity (Phase 213)
# --------------------------------------------------------------------------
def test_tensor_parallel_mlp_parity():
    mesh = DeviceMesh([2], [0, 1])
    in_features, hidden_features, out_features = 8, 16, 4

    # Build reference dense weights
    np.random.seed(42)
    w1_master = np.random.randn(hidden_features, in_features).astype(np.float32) * 0.1
    b1_master = np.random.randn(hidden_features).astype(np.float32) * 0.1
    w2_master = np.random.randn(out_features, hidden_features).astype(np.float32) * 0.1
    b2_master = np.random.randn(out_features).astype(np.float32) * 0.1

    # Dense forward reference
    x_test_np = np.random.randn(2, in_features).astype(np.float32)
    h_dense = x_test_np @ w1_master.T + b1_master
    gelu_dense = 0.5 * h_dense * (1.0 + np.vectorize(math.erf)(h_dense / math.sqrt(2.0)))
    y_dense = gelu_dense @ w2_master.T + b2_master

    # Initialize TensorParallelMLP
    tp_mlp = TensorParallelMLP(in_features, hidden_features, out_features, mesh=mesh)

    # Inject exact master weights into TP shards
    split_h = hidden_features // 2
    # FC1 shards (ColumnParallel)
    tp_mlp.fc1.weight_shards[0]._handle = NDArray.from_buffer(w1_master[:split_h, :], copy=True)._handle
    tp_mlp.fc1.weight_shards[1]._handle = NDArray.from_buffer(w1_master[split_h:, :], copy=True)._handle
    tp_mlp.fc1.bias_shards[0]._handle = NDArray.from_buffer(b1_master[:split_h], copy=True)._handle
    tp_mlp.fc1.bias_shards[1]._handle = NDArray.from_buffer(b1_master[split_h:], copy=True)._handle

    # FC2 shards (RowParallel)
    tp_mlp.fc2.weight_shards[0]._handle = NDArray.from_buffer(w2_master[:, :split_h], copy=True)._handle
    tp_mlp.fc2.weight_shards[1]._handle = NDArray.from_buffer(w2_master[:, split_h:], copy=True)._handle
    tp_mlp.fc2.bias._handle = NDArray.from_buffer(b2_master, copy=True)._handle

    # Execute Tensor Parallel MLP forward pass
    x_tp = knp.array(x_test_np)
    y_tp = tp_mlp(x_tp)

    # Strict numerical parity check: TP vs Dense Baseline
    np.testing.assert_allclose(y_tp.to_numpy(), y_dense, rtol=1e-4, atol=1e-4)

# --------------------------------------------------------------------------
# Test 11: Pipeline Parallelism 1F1B Micro-Batch Schedule (Phase 214)
# --------------------------------------------------------------------------
def test_pipeline_parallel_1f1b():
    # 2 Stages: Stage 0 (Linear 8->16) -> Stage 1 (Linear 16->4)
    stage0 = PipelineStage(nn.Linear(8, 16), stage_id=0, num_stages=2, device_id=0)
    stage1 = PipelineStage(nn.Linear(16, 4), stage_id=1, num_stages=2, device_id=1)

    pp = PipelineParallel([stage0, stage1], num_microbatches=4)

    # 16 samples split into 4 microbatches of 4 samples
    x = knp.ones((16, 8), dtype="float32")
    targets = knp.zeros((16, 4), dtype="float32")

    # Forward-only micro-batching
    outputs = pp.forward(x)
    assert len(outputs) == 4
    for mb_out in outputs:
        assert mb_out.shape == (4, 4)

    # Full 1F1B Forward & Backward execution
    outs, total_loss = pp.forward_and_backward(x, targets, losses.mse_loss)
    assert len(outs) == 4
    assert total_loss >= 0.0
    # Parameters in both stages should receive accumulated gradients
    assert stage0.module.parameters()[0].grad is not None
    assert stage1.module.parameters()[0].grad is not None

# --------------------------------------------------------------------------
# Test 12: FSDP / ZeRO-3 Parameter Sharding & Gradient Aggregation (Phase 215)
# --------------------------------------------------------------------------
def test_fsdp_zero3_parameter_sharding():
    mesh = DeviceMesh([2], [0, 1])
    base_linear = nn.Linear(8, 4, bias=True)

    # Wrap in FSDP
    fsdp = FSDP(base_linear, mesh=mesh, reshard_after_forward=True)
    assert len(fsdp.param_shards) == 2
    assert "weight" in fsdp.param_shards
    assert "bias" in fsdp.param_shards

    # Each rank holds exactly half the parameter elements
    weight_total_size = 4 * 8
    assert fsdp.param_shards["weight"][0].size == weight_total_size // 2
    assert fsdp.param_shards["weight"][1].size == weight_total_size // 2

    # Forward pass executes transient parameter AllGather and reshards memory
    x = knp.ones((3, 8), dtype="float32")
    out = fsdp(x)
    assert out.shape == (3, 4)

    # Verify steady-state resharding to empty placeholder (memory freed)
    assert fsdp.module.parameters()[0].size == 1

    # Reduce-Scatter Gradients verification
    fake_grads = {
        "weight": [knp.ones((16,), dtype="float32"), knp.full((16,), 2.0, dtype="float32")]
    }
    scattered_grads = fsdp.reduce_scatter_gradients(fake_grads)
    assert "weight" in scattered_grads
    # 16 elements summed (1 + 2 = 3) and scattered to 8 elements per rank
    assert scattered_grads["weight"].shape == (8,)
    np.testing.assert_array_equal(scattered_grads["weight"].to_numpy(), np.full((8,), 3.0, dtype=np.float32))
