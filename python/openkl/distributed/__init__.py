"""
OpenKL Distributed Subpackage: Multi-node clustering, partition meshes & consensus.
"""
from .cluster import *
from . import cluster as distributed
from .federated import *
from .consensus import *
from .partitioning import *

# Track D: Distributed Multi-Node SPMD, Mesh Device Topologies & Tensor Parallelism (Phases 211–215)
from .mesh import DeviceMesh, Placement, Shard, Replicate, Partial, DTensor, distribute_tensor
from .collectives import all_reduce, all_gather, reduce_scatter, broadcast, send, recv
from .tensor_parallel import ColumnParallelLinear, RowParallelLinear, TensorParallelMLP
from .pipeline import PipelineStage, PipelineParallel
from .fsdp import FSDP

__all__ = [
    'DistributedDataFrame', 'init_cluster', 'shutdown_cluster', 'cluster_info',
    'ShufflePartition', 'ShuffleBucketManager', 'LineageGraph',
    'Partition', 'PartitionSet', 'row_slice_partition', 'hash_partition', 'round_robin_partition',
    'RaftNode', 'RaftCluster', 'ConsensusCoordinator',
    'FederatedEngine', 'federated_sql',
    # Track D
    'DeviceMesh', 'Placement', 'Shard', 'Replicate', 'Partial', 'DTensor', 'distribute_tensor',
    'all_reduce', 'all_gather', 'reduce_scatter', 'broadcast', 'send', 'recv',
    'ColumnParallelLinear', 'RowParallelLinear', 'TensorParallelMLP',
    'PipelineStage', 'PipelineParallel', 'FSDP'
]
