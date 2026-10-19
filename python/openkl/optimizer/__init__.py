"""
OpenKL Optimizer: Autonomous Native Query Optimizer & Adaptive Execution (Phases 281–285).
"""

from .sketches import HyperLogLog64, CountMinSketch64, HeavyHitter
from .join_order import (
    PhysicalJoinType,
    JoinTable,
    JoinPredicate,
    CostModelConfig,
    PlanNode,
    DPJoinOptimizer,
)
from .aqe import (
    PartitionMetric,
    StageMetrics,
    AdaptiveActionType,
    AdaptivePlanUpdate,
    ExecutionTask,
    AQECoordinator,
)
from .self_tuning import (
    BitSlicedIndex,
    GroupByPattern,
    WorkloadAnalyzer,
    ViewDefinition,
    MaterializedView,
    MaterializedViewEngine,
)
from .multi_query import (
    QueryOpType,
    QueryExprNode,
    MergedPlanDAG,
    MultiQueryOptimizer,
    ConsumerFilter,
    SharedScanPipeline,
)

__all__ = [
    # Phase 281
    "HyperLogLog64",
    "CountMinSketch64",
    "HeavyHitter",
    # Phase 282
    "PhysicalJoinType",
    "JoinTable",
    "JoinPredicate",
    "CostModelConfig",
    "PlanNode",
    "DPJoinOptimizer",
    # Phase 283
    "PartitionMetric",
    "StageMetrics",
    "AdaptiveActionType",
    "AdaptivePlanUpdate",
    "ExecutionTask",
    "AQECoordinator",
    # Phase 284
    "BitSlicedIndex",
    "GroupByPattern",
    "WorkloadAnalyzer",
    "ViewDefinition",
    "MaterializedView",
    "MaterializedViewEngine",
    # Phase 285
    "QueryOpType",
    "QueryExprNode",
    "MergedPlanDAG",
    "MultiQueryOptimizer",
    "ConsumerFilter",
    "SharedScanPipeline",
]
