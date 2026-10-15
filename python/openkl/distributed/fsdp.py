"""
OpenKL Fully Sharded Data Parallel (FSDP / ZeRO-3) Engine (Phase 215).
Shards model parameters, gradients, and optimizer states across data-parallel devices,
performing dynamic AllGather on forward/backward and ReduceScatter for gradient aggregation.
"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from openkl.ndarray import NDArray
from openkl.nn import Module, Parameter
from .mesh import DeviceMesh
from .collectives import all_gather, reduce_scatter

class FSDP(Module):
    """
    Phase 215: Fully Sharded Data Parallel (FSDP / ZeRO-3) Wrapper.
    Reduces memory consumption by 1/K across K devices by sharding:
      1. Model Parameters (sharded in steady state; AllGathered transiently for forward/backward)
      2. Gradients (ReduceScattered immediately after backward)
      3. Optimizer States (only updated for local parameter shard)
    """
    def __init__(self, module: Module, mesh: Optional[DeviceMesh] = None, reshard_after_forward: bool = True):
        super().__init__()
        self.module = module
        self.mesh = mesh if mesh is not None else DeviceMesh([2], [0, 1])
        self.reshard_after_forward = reshard_after_forward
        self.world_size = self.mesh.size

        # Shard all module parameters across the mesh
        self.param_shards: Dict[str, Dict[int, NDArray]] = {}
        self.orig_shapes: Dict[str, Tuple[int, ...]] = {}

        for name, param in self.module.named_parameters():
            self.orig_shapes[name] = param.shape
            p_np = param.to_numpy()
            total_elems = param.size
            shard_size = (total_elems + self.world_size - 1) // self.world_size
            pad_len = shard_size * self.world_size - total_elems

            p_flat = np.pad(p_np.flatten(), (0, pad_len))
            split_p = np.split(p_flat, self.world_size)

            self.param_shards[name] = {
                dev: NDArray.from_buffer(split_p[r], copy=True, dtype=param.dtype)
                for r, dev in enumerate(self.mesh.device_ids)
            }

    def _unshard_parameters(self, device_id: int) -> None:
        """Transient AllGather to reconstruct full parameter buffers on the active device."""
        named_params = dict(self.module.named_parameters())
        for name, shards in self.param_shards.items():
            shard_list = [shards[dev] for dev in self.mesh.device_ids]
            gathered = all_gather(shard_list, axis=0)
            full_flat = gathered[0].to_numpy()
            orig_shape = self.orig_shapes[name]
            orig_size = 1
            for s in orig_shape: orig_size *= s
            full_unpadded = full_flat[:orig_size].reshape(orig_shape)
            full_arr = NDArray.from_buffer(full_unpadded, copy=True, dtype=named_params[name].dtype)
            full_arr.requires_grad = True
            named_params[name]._handle = full_arr._handle

    def _reshard_parameters(self) -> None:
        """Drop full parameter buffers to reclaim memory after computation."""
        # Replace un-sharded parameter buffers with dummy empty buffers
        if self.reshard_after_forward:
            named_params = dict(self.module.named_parameters())
            for name in self.param_shards:
                named_params[name]._handle = NDArray.create([1], dtype=named_params[name].dtype)._handle

    def forward(self, x: NDArray, device_id: int = 0) -> NDArray:
        # 1. Transient AllGather: un-shard parameters
        self._unshard_parameters(device_id)

        # 2. Local Forward Execution
        out = self.module(x)

        # 3. Reshard parameters to minimize peak VRAM
        self._reshard_parameters()
        return out

    def reduce_scatter_gradients(self, rank_grads: Dict[str, List[NDArray]]) -> Dict[str, NDArray]:
        """
        ReduceScatter local device gradients so that each rank only retains its 1/K gradient slice.
        """
        sharded_grads: Dict[str, NDArray] = {}
        for name, grad_list in rank_grads.items():
            scattered = reduce_scatter(grad_list, op="sum", axis=0)
            sharded_grads[name] = scattered[0]
        return sharded_grads
