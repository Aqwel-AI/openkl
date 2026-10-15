"""
OpenKL DeviceMesh & Distributed Tensor (DTensor) Engine.
Implements SPMD multi-device topologies, sharding placements (Shard, Replicate, Partial),
and global-view tensor abstractions across multi-GPU and multi-node clusters.
"""

from typing import List, Tuple, Sequence, Dict, Any, Optional, Union
import numpy as np
import openkl._openkl as _native
from openkl.ndarray import NDArray

class Placement:
    """Base class for distributed tensor placement specifications."""
    def __init__(self, p_type: _native.PlacementType, shard_axis: int = 0, reduce_op: str = "sum"):
        self._handle = _native.Placement(p_type, shard_axis, reduce_op)
        self.type = p_type
        self.shard_axis = shard_axis
        self.reduce_op = reduce_op

    @property
    def is_sharded(self) -> bool:
        return self.type == _native.PlacementType.Shard

    @property
    def is_replicated(self) -> bool:
        return self.type == _native.PlacementType.Replicate

    @property
    def is_partial(self) -> bool:
        return self.type == _native.PlacementType.Partial

    def __repr__(self) -> str:
        return repr(self._handle)

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Placement):
            return False
        return (self.type == other.type and
                self.shard_axis == other.shard_axis and
                self.reduce_op == other.reduce_op)

class Shard(Placement):
    """Shards tensor along the specified dimension axis across the mesh dimension."""
    def __init__(self, axis: int = 0):
        super().__init__(_native.PlacementType.Shard, shard_axis=axis)

class Replicate(Placement):
    """Replicates the identical tensor on every device along the mesh dimension."""
    def __init__(self):
        super().__init__(_native.PlacementType.Replicate)

class Partial(Placement):
    """Represents a pending collective reduction (e.g. after row-parallel contraction)."""
    def __init__(self, reduce_op: str = "sum"):
        super().__init__(_native.PlacementType.Partial, reduce_op=reduce_op)

class DeviceMesh:
    """
    Phase 211: N-Dimensional Device Grid Topology.
    Maps physical/virtual device IDs across multi-dimensional coordinate axes (e.g. 'dp', 'tp', 'pp').
    """
    def __init__(self, shape: Sequence[int],
                 device_ids: Optional[Sequence[int]] = None,
                 mesh_dim_names: Optional[Sequence[str]] = None):
        shape_list = [int(s) for s in shape]
        dev_list = [int(d) for d in device_ids] if device_ids is not None else []
        names_list = [str(n) for n in mesh_dim_names] if mesh_dim_names is not None else []

        self._handle = _native.DeviceMesh(shape_list, dev_list, names_list)
        self.shape = tuple(self._handle.shape)
        self.device_ids = tuple(self._handle.device_ids)
        self.mesh_dim_names = tuple(self._handle.mesh_dim_names)

    @property
    def size(self) -> int:
        return self._handle.size

    @property
    def ndim(self) -> int:
        return self._handle.ndim

    def dim_size(self, dim: Union[int, str]) -> int:
        if isinstance(dim, str):
            return self._handle.dim_size(dim)
        return self._handle.dim_size(int(dim))

    def get_coords(self, device_id: int) -> Tuple[int, ...]:
        return tuple(self._handle.get_coords(int(device_id)))

    def get_device_id(self, coords: Sequence[int]) -> int:
        return self._handle.get_device_id([int(c) for c in coords])

    def get_dim_device_ids(self, dim_idx: int, slice_idx: int) -> List[int]:
        return self._handle.get_dim_device_ids(int(dim_idx), int(slice_idx))

    def __repr__(self) -> str:
        return repr(self._handle)

class DTensor:
    """
    Phase 211: Distributed Tensor across a DeviceMesh.
    Provides global tensor semantics while physically sharding memory across devices.
    """
    def __init__(self, global_shape: Sequence[int],
                 dtype: str,
                 device_mesh: DeviceMesh,
                 placements: Sequence[Placement],
                 shards: Dict[int, NDArray]):
        self.global_shape = tuple(global_shape)
        self.dtype = str(dtype).lower()
        self.device_mesh = device_mesh
        self.placements = list(placements)
        self._shards = shards

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.global_shape

    @property
    def ndim(self) -> int:
        return len(self.global_shape)

    def to_local(self, device_id: Optional[int] = None) -> NDArray:
        """Returns the local physical NDArray shard on the given device (default: device 0)."""
        dev = device_id if device_id is not None else self.device_mesh.device_ids[0]
        if dev not in self._shards:
            raise KeyError(f"Device {dev} not present in DTensor shards")
        return self._shards[dev]

    def full_tensor(self) -> NDArray:
        """
        Reconstructs and gathers the full global tensor across the device mesh.
        """
        # 1D Mesh Gathering
        if len(self.device_mesh.shape) == 1:
            p = self.placements[0]
            if p.is_replicated:
                return self.to_local()
            elif p.is_sharded:
                shard_list = [self._shards[dev] for dev in self.device_mesh.device_ids]
                native_shards = [s._handle for s in shard_list]
                full_handle = _native.mesh_gather_shards(native_shards, p.shard_axis)
                return NDArray(full_handle)
            elif p.is_partial:
                # All-reduce partial shards
                shard_list = [self._shards[dev] for dev in self.device_mesh.device_ids]
                native_shards = [s._handle for s in shard_list]
                reduced_handles = _native.mesh_all_reduce(native_shards, p.reduce_op)
                return NDArray(reduced_handles[0])

        # 2D Mesh Gathering
        # Handle 2D meshes by first resolving dim 1, then dim 0
        p0, p1 = self.placements[0], self.placements[1]
        shape_0, shape_1 = self.device_mesh.shape[0], self.device_mesh.shape[1]

        # Gather along inner dimension (tp) first
        intermediate_shards: List[NDArray] = []
        for r in range(shape_0):
            row_devs = self.device_mesh.get_dim_device_ids(0, r)
            row_shards = [self._shards[d] for d in row_devs]
            if p1.is_sharded:
                native_s = [s._handle for s in row_shards]
                row_full = NDArray(_native.mesh_gather_shards(native_s, p1.shard_axis))
            elif p1.is_partial:
                native_s = [s._handle for s in row_shards]
                row_full = NDArray(_native.mesh_all_reduce(native_s, p1.reduce_op)[0])
            else:
                row_full = row_shards[0]
            intermediate_shards.append(row_full)

        # Gather along outer dimension (dp)
        if p0.is_sharded:
            native_inter = [s._handle for s in intermediate_shards]
            return NDArray(_native.mesh_gather_shards(native_inter, p0.shard_axis))
        elif p0.is_partial:
            native_inter = [s._handle for s in intermediate_shards]
            return NDArray(_native.mesh_all_reduce(native_inter, p0.reduce_op)[0])
        else:
            return intermediate_shards[0]

    def redistribute(self, mesh: DeviceMesh, placements: Sequence[Placement]) -> 'DTensor':
        """
        Phase 211: Re-shards or replicates tensor across a target placement scheme.
        """
        full = self.full_tensor()
        return distribute_tensor(full, mesh, placements)

    # Element-wise Arithmetic Overloads
    def __add__(self, other: Any) -> 'DTensor':
        return self._elementwise_binary(other, lambda a, b: a + b)

    def __sub__(self, other: Any) -> 'DTensor':
        return self._elementwise_binary(other, lambda a, b: a - b)

    def __mul__(self, other: Any) -> 'DTensor':
        return self._elementwise_binary(other, lambda a, b: a * b)

    def __truediv__(self, other: Any) -> 'DTensor':
        return self._elementwise_binary(other, lambda a, b: a / b)

    def _elementwise_binary(self, other: Any, op_fn: Any) -> 'DTensor':
        new_shards: Dict[int, NDArray] = {}
        if isinstance(other, DTensor):
            assert self.device_mesh.device_ids == other.device_mesh.device_ids, "Meshes must match"
            for dev in self.device_mesh.device_ids:
                new_shards[dev] = op_fn(self._shards[dev], other._shards[dev])
            return DTensor(self.global_shape, self.dtype, self.device_mesh, self.placements, new_shards)
        else:
            for dev in self.device_mesh.device_ids:
                new_shards[dev] = op_fn(self._shards[dev], other)
            return DTensor(self.global_shape, self.dtype, self.device_mesh, self.placements, new_shards)

    def __matmul__(self, other: 'DTensor') -> 'DTensor':
        """
        SPMD Distributed Matrix Multiplication.
        Supports Megatron Column-Parallel and Row-Parallel contractions.
        """
        assert isinstance(other, DTensor), "Matmul only supported between DTensors"
        M, K1 = self.global_shape[-2], self.global_shape[-1]
        K2, N = other.global_shape[-2], other.global_shape[-1]
        assert K1 == K2, f"Matrix dimension mismatch: {K1} vs {K2}"

        # Case 1: Replicate @ Shard(1) -> Shard(1) (Column Parallel)
        p_self, p_other = self.placements[0], other.placements[0]
        new_shards: Dict[int, NDArray] = {}

        if p_self.is_replicated and p_other.is_sharded and p_other.shard_axis == 1:
            for dev in self.device_mesh.device_ids:
                new_shards[dev] = self._shards[dev] @ other._shards[dev]
            out_shape = list(self.global_shape[:-2]) + [M, N]
            return DTensor(out_shape, self.dtype, self.device_mesh, [Shard(1)], new_shards)

        # Case 2: Shard(1) @ Shard(0) -> Partial("sum") (Row Parallel)
        elif p_self.is_sharded and p_self.shard_axis == 1 and p_other.is_sharded and p_other.shard_axis == 0:
            for dev in self.device_mesh.device_ids:
                new_shards[dev] = self._shards[dev] @ other._shards[dev]
            out_shape = list(self.global_shape[:-2]) + [M, N]
            return DTensor(out_shape, self.dtype, self.device_mesh, [Partial("sum")], new_shards)

        # General fallback: local matmul
        for dev in self.device_mesh.device_ids:
            new_shards[dev] = self._shards[dev] @ other._shards[dev]
        out_shape = list(self.global_shape[:-2]) + [M, N]
        return DTensor(out_shape, self.dtype, self.device_mesh, self.placements, new_shards)

    def sum(self, axis: Optional[int] = None) -> Union['DTensor', float]:
        full = self.full_tensor()
        return full.sum(axis=axis)

    def __repr__(self) -> str:
        return (f"DTensor(shape={self.global_shape}, dtype='{self.dtype}', "
                f"mesh={self.device_mesh.shape}, placements={self.placements})")

def distribute_tensor(tensor: Any, mesh: DeviceMesh, placements: Sequence[Placement]) -> DTensor:
    """
    Phase 211: Partitions an OpenKL NDArray or array-like object across a DeviceMesh.
    """
    if not isinstance(tensor, NDArray):
        from .. import numpy as knp
        tensor = knp.array(tensor)

    global_shape = tensor.shape
    dtype = tensor.dtype

    if len(mesh.shape) == 1:
        p = placements[0]
        shards: Dict[int, NDArray] = {}
        if p.is_replicated:
            for dev in mesh.device_ids:
                shards[dev] = tensor.copy()
        elif p.is_sharded:
            native_shards = _native.mesh_shard_tensor(tensor._handle, mesh.size, p.shard_axis)
            for dev, s in zip(mesh.device_ids, native_shards):
                shards[dev] = NDArray(s)
        elif p.is_partial:
            # Replicated initial tensor labeled as partial
            for dev in mesh.device_ids:
                shards[dev] = tensor.copy()
        return DTensor(global_shape, dtype, mesh, placements, shards)

    elif len(mesh.shape) == 2:
        p0, p1 = placements[0], placements[1]
        shape_0, shape_1 = mesh.shape[0], mesh.shape[1]

        # 1. First shard along outer dim (dp)
        if p0.is_sharded:
            outer_shards = [NDArray(h) for h in _native.mesh_shard_tensor(tensor._handle, shape_0, p0.shard_axis)]
        else:
            outer_shards = [tensor.copy() for _ in range(shape_0)]

        # 2. Next shard each outer shard along inner dim (tp)
        final_shards: Dict[int, NDArray] = {}
        for r, o_shard in enumerate(outer_shards):
            if p1.is_sharded:
                inner_shards = [NDArray(h) for h in _native.mesh_shard_tensor(o_shard._handle, shape_1, p1.shard_axis)]
            else:
                inner_shards = [o_shard.copy() for _ in range(shape_1)]

            for c, in_shard in enumerate(inner_shards):
                dev_id = mesh.get_device_id([r, c])
                final_shards[dev_id] = in_shard

        return DTensor(global_shape, dtype, mesh, placements, final_shards)

    raise NotImplementedError("Meshes of dimension > 2 not yet supported")
