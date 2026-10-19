"""
Self-Tuning Secondary Indices & Automatic Materialized Views (Phase 284).
Bit-Sliced Indexing, Workload Frequency Analysis, and Incremental View Maintenance.
"""

from .. import _openkl

BitSlicedIndex = _openkl.BitSlicedIndex
GroupByPattern = _openkl.GroupByPattern
WorkloadAnalyzer = _openkl.WorkloadAnalyzer
ViewDefinition = _openkl.ViewDefinition
MaterializedView = _openkl.MaterializedView
MaterializedViewEngine = _openkl.MaterializedViewEngine

__all__ = [
    "BitSlicedIndex",
    "GroupByPattern",
    "WorkloadAnalyzer",
    "ViewDefinition",
    "MaterializedView",
    "MaterializedViewEngine",
]
