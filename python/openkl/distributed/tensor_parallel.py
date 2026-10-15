"""
OpenKL Distributed Tensor Parallelism (Phase 213).
Implements Megatron-LM style ColumnParallelLinear, RowParallelLinear, and
TensorParallelMLP with optimal communication overlapping (1 AllReduce forward / 1 AllReduce backward).
"""

from typing import List, Tuple, Dict, Any, Optional, Union
import math
import numpy as np
from openkl.ndarray import NDArray
from openkl.nn import Module, Parameter
from .mesh import DeviceMesh, DTensor, Shard, Replicate, distribute_tensor
from .collectives import all_reduce, all_gather

class ColumnParallelLinear(Module):
    """
    Phase 213: Megatron-LM Column-Parallel Linear Layer.
    Partitions weight matrix W [out_features, in_features] along dimension 0 (output features).
    Each device i holds W_i [out_features / K, in_features].
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 mesh: Optional[DeviceMesh] = None, gather_output: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.mesh = mesh if mesh is not None else DeviceMesh([2], [0, 1])
        self.gather_output = gather_output

        K = self.mesh.size
        assert out_features % K == 0, f"out_features ({out_features}) must be divisible by TP world size ({K})"
        self.split_out_features = out_features // K

        k = 1.0 / math.sqrt(in_features)
        self.weight_shards: Dict[int, Parameter] = {}
        self.bias_shards: Dict[int, Optional[Parameter]] = {}

        # Master weights for differential verification
        master_w = np.random.uniform(-k, k, size=(out_features, in_features)).astype(np.float32)
        master_b = np.random.uniform(-k, k, size=(out_features,)).astype(np.float32) if bias else None

        for rank, dev in enumerate(self.mesh.device_ids):
            w_slice = master_w[rank * self.split_out_features : (rank + 1) * self.split_out_features, :]
            param_w = Parameter(NDArray.from_buffer(w_slice, copy=True))
            setattr(self, f"weight_{dev}", param_w)
            self.weight_shards[dev] = param_w

            if bias and master_b is not None:
                b_slice = master_b[rank * self.split_out_features : (rank + 1) * self.split_out_features]
                param_b = Parameter(NDArray.from_buffer(b_slice, copy=True))
                setattr(self, f"bias_{dev}", param_b)
                self.bias_shards[dev] = param_b
            else:
                self.bias_shards[dev] = None

    def forward(self, x: Union[NDArray, DTensor]) -> Union[NDArray, DTensor]:
        # Input x is replicated across TP mesh
        local_x = x.to_local() if isinstance(x, DTensor) else x
        local_outs: Dict[int, NDArray] = {}

        for dev in self.mesh.device_ids:
            w = self.weight_shards[dev]
            out = local_x @ w.T
            if self.bias_shards[dev] is not None:
                out = out + self.bias_shards[dev]
            local_outs[dev] = out

        if self.gather_output:
            # AllGather across TP devices to output full global tensor
            out_list = [local_outs[d] for d in self.mesh.device_ids]
            gathered = all_gather(out_list, axis=-1)
            return gathered[0]
        else:
            # Keep output sharded along last dimension
            out_shape = list(local_x.shape[:-1]) + [self.out_features]
            return DTensor(out_shape, local_x.dtype, self.mesh, [Shard(-1)], local_outs)

class RowParallelLinear(Module):
    """
    Phase 213: Megatron-LM Row-Parallel Linear Layer.
    Partitions weight matrix W [out_features, in_features] along dimension 1 (input features).
    Each device i holds W_i [out_features, in_features / K].
    Performs exactly ONE AllReduce(sum) across devices to produce the final output.
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 mesh: Optional[DeviceMesh] = None, input_is_parallel: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.mesh = mesh if mesh is not None else DeviceMesh([2], [0, 1])
        self.input_is_parallel = input_is_parallel

        K = self.mesh.size
        assert in_features % K == 0, f"in_features ({in_features}) must be divisible by TP world size ({K})"
        self.split_in_features = in_features // K

        k = 1.0 / math.sqrt(in_features)
        self.weight_shards: Dict[int, Parameter] = {}

        # Master weights for differential verification
        master_w = np.random.uniform(-k, k, size=(out_features, in_features)).astype(np.float32)
        if bias:
            b_init = np.random.uniform(-k, k, size=(out_features,)).astype(np.float32)
            self.bias: Optional[Parameter] = Parameter(NDArray.from_buffer(b_init, copy=True))
        else:
            self.bias = None

        for rank, dev in enumerate(self.mesh.device_ids):
            w_slice = master_w[:, rank * self.split_in_features : (rank + 1) * self.split_in_features]
            param_w = Parameter(NDArray.from_buffer(w_slice, copy=True))
            setattr(self, f"weight_{dev}", param_w)
            self.weight_shards[dev] = param_w

    def forward(self, x: Union[NDArray, DTensor]) -> NDArray:
        # If input is not already parallelized, shard it along last dimension
        if isinstance(x, DTensor):
            x_shards = x._shards
        else:
            split_x = np.split(x.to_numpy(), self.mesh.size, axis=-1)
            x_shards = {dev: NDArray.from_buffer(split_x[i], copy=True) for i, dev in enumerate(self.mesh.device_ids)}

        # Local matrix multiplication: Z_i = X_i @ W_i^T
        partial_outs: List[NDArray] = []
        for dev in self.mesh.device_ids:
            w = self.weight_shards[dev]
            x_i = x_shards[dev]
            partial_outs.append(x_i @ w.T)

        # Single AllReduce(sum) across TP devices
        reduced_outs = all_reduce(partial_outs, op="sum")
        final_out = reduced_outs[0]

        if self.bias is not None:
            final_out = final_out + self.bias

        return final_out

class TensorParallelMLP(Module):
    """
    Phase 213: End-to-End Megatron-LM Tensor Parallel MLP Block.
    ColumnParallelLinear -> Activation -> RowParallelLinear.
    Guarantees exactly ONE AllReduce communication collective across the whole block!
    """
    def __init__(self, in_features: int, hidden_features: int, out_features: int,
                 mesh: Optional[DeviceMesh] = None):
        super().__init__()
        self.mesh = mesh if mesh is not None else DeviceMesh([2], [0, 1])
        # Column parallel without output gathering (keeps activations sharded)
        self.fc1 = ColumnParallelLinear(in_features, hidden_features, bias=True, mesh=self.mesh, gather_output=False)
        # Row parallel takes sharded activations and accumulates via single AllReduce
        self.fc2 = RowParallelLinear(hidden_features, out_features, bias=True, mesh=self.mesh, input_is_parallel=True)

    def forward(self, x: NDArray) -> NDArray:
        h_sharded = self.fc1(x)
        # Apply activation locally on each device's shard with zero communication
        act_shards: Dict[int, NDArray] = {}
        for dev in self.mesh.device_ids:
            shard = h_sharded._shards[dev]
            # GELU activation: 0.5 * x * (1 + erf(x / sqrt(2)))
            x_np = shard.to_numpy()
            gelu_np = (0.5 * x_np * (1.0 + np.vectorize(math.erf)(x_np / math.sqrt(2.0)))).astype(x_np.dtype)
            act_shards[dev] = NDArray.from_buffer(gelu_np, copy=True, dtype=shard.dtype)

        h_act = DTensor(h_sharded.global_shape, h_sharded.dtype, self.mesh, [Shard(-1)], act_shards)
        return self.fc2(h_act)
