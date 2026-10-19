"""
Adaptive Query Execution (AQE) & Runtime Skew Re-Planning (Phase 283).
Dynamic join conversion, data skew splitting, and partition coalescing.
"""

from .. import _openkl

PartitionMetric = _openkl.PartitionMetric
StageMetrics = _openkl.StageMetrics
AdaptiveActionType = _openkl.AdaptiveActionType
AdaptivePlanUpdate = _openkl.AdaptivePlanUpdate
ExecutionTask = _openkl.ExecutionTask
AQECoordinator = _openkl.AQECoordinator

__all__ = [
    "PartitionMetric",
    "StageMetrics",
    "AdaptiveActionType",
    "AdaptivePlanUpdate",
    "ExecutionTask",
    "AQECoordinator",
]
