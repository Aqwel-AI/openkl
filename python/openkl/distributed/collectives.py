"""
OpenKL Inter-Device Collective Communication Engine (Phase 212).
High-performance Ring / Tree AllReduce, AllGather, ReduceScatter, Broadcast,
and Peer-to-Peer Point-to-Point transfer primitives.
"""

from typing import List, Dict, Any, Union, Optional, Tuple
import openkl._openkl as _native
from openkl.ndarray import NDArray
from .mesh import DTensor, Replicate, Shard, Placement

# In-memory point-to-point message queues for peer-to-peer transfers
_P2P_CHANNELS: Dict[Tuple[int, int], List[NDArray]] = {}

def all_reduce(tensors: Union[List[NDArray], DTensor], op: str = "sum") -> Union[List[NDArray], DTensor]:
    """
    Phase 212: Collective AllReduce across participating devices.
    Performs element-wise reduction (sum, avg, prod) and distributes identical reduced tensors.
    """
    if isinstance(tensors, DTensor):
        dt = tensors
        devs = dt.device_mesh.device_ids
        shards_list = [dt._shards[d]._handle for d in devs]
        reduced_handles = _native.mesh_all_reduce(shards_list, str(op).lower())
        new_shards = {d: NDArray(h) for d, h in zip(devs, reduced_handles)}
        return DTensor(dt.global_shape, dt.dtype, dt.device_mesh, [Replicate()], new_shards)

    native_list = [t._handle for t in tensors]
    reduced = _native.mesh_all_reduce(native_list, str(op).lower())
    return [NDArray(h) for h in reduced]

def all_gather(shards: Union[List[NDArray], DTensor], axis: int = 0) -> Union[List[NDArray], DTensor]:
    """
    Phase 212: Collective AllGather across participating devices.
    Concatenates shards along `axis` and distributes the full tensor to all devices.
    """
    if isinstance(shards, DTensor):
        dt = shards
        devs = dt.device_mesh.device_ids
        shards_list = [dt._shards[d]._handle for d in devs]
        full_handles = _native.mesh_all_gather(shards_list, int(axis))
        new_shards = {d: NDArray(h) for d, h in zip(devs, full_handles)}
        return DTensor(dt.global_shape, dt.dtype, dt.device_mesh, [Replicate()], new_shards)

    native_list = [s._handle for s in shards]
    full_list = _native.mesh_all_gather(native_list, int(axis))
    return [NDArray(h) for h in full_list]

def reduce_scatter(tensors: Union[List[NDArray], DTensor], op: str = "sum", axis: int = 0) -> Union[List[NDArray], DTensor]:
    """
    Phase 212: Collective ReduceScatter across participating devices.
    Reduces tensors across devices and scatters equal slices along `axis` to each device.
    """
    if isinstance(tensors, DTensor):
        dt = tensors
        devs = dt.device_mesh.device_ids
        shards_list = [dt._shards[d]._handle for d in devs]
        scattered_handles = _native.mesh_reduce_scatter(shards_list, str(op).lower(), int(axis))
        new_shards = {d: NDArray(h) for d, h in zip(devs, scattered_handles)}
        return DTensor(dt.global_shape, dt.dtype, dt.device_mesh, [Shard(axis)], new_shards)

    native_list = [t._handle for t in tensors]
    scattered = _native.mesh_reduce_scatter(native_list, str(op).lower(), int(axis))
    return [NDArray(h) for h in scattered]

def broadcast(tensor: NDArray, root_device: int = 0, world_size: int = 1) -> List[NDArray]:
    """
    Phase 212: Collective Broadcast of an array from root device to all mesh devices.
    """
    handles = _native.mesh_broadcast(tensor._handle, int(root_device), int(world_size))
    return [NDArray(h) for h in handles]

def send(tensor: NDArray, dst_device: int, src_device: int = 0) -> None:
    """
    Phase 212: Peer-to-peer point-to-point send to destination device.
    """
    channel = (src_device, dst_device)
    if channel not in _P2P_CHANNELS:
        _P2P_CHANNELS[channel] = []
    _P2P_CHANNELS[channel].append(tensor.copy())

def recv(src_device: int, dst_device: int = 0) -> NDArray:
    """
    Phase 212: Peer-to-peer point-to-point receive from source device.
    """
    channel = (src_device, dst_device)
    if channel not in _P2P_CHANNELS or len(_P2P_CHANNELS[channel]) == 0:
        raise RuntimeError(f"No message available in P2P channel from device {src_device} to {dst_device}")
    return _P2P_CHANNELS[channel].pop(0)
