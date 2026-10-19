"""
Multi-Query Subexpression Merging & Common Plan Elimination (Phase 285).
Multi-Query DAG optimization and shared-memory scan pipelines.
"""

from .. import _openkl

QueryOpType = _openkl.QueryOpType
QueryExprNode = _openkl.QueryExprNode
MergedPlanDAG = _openkl.MergedPlanDAG
MultiQueryOptimizer = _openkl.MultiQueryOptimizer
ConsumerFilter = _openkl.ConsumerFilter
SharedScanPipeline = _openkl.SharedScanPipeline

__all__ = [
    "QueryOpType",
    "QueryExprNode",
    "MergedPlanDAG",
    "MultiQueryOptimizer",
    "ConsumerFilter",
    "SharedScanPipeline",
]
