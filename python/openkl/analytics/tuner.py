"""
OpenKL Autonomous Workload Auto-Tuner & Self-Driving Secondary Indices (openkl.tuner).

Analyzes historical query execution traces, models benefit/cost utility metrics,
and autonomously builds secondary indices (Zonemap, Bitmap, BTree) and clusters physical data.
"""

from typing import List, Optional, Union
from .. import _openkl

# Re-export C++ primitives
IndexType = _openkl.IndexType
index_type_to_string = _openkl.index_type_to_string
string_to_index_type = _openkl.string_to_index_type
ColumnAccessStats = _openkl.ColumnAccessStats
IndexRecommendation = _openkl.IndexRecommendation
QueryTelemetryCollector = _openkl.QueryTelemetryCollector
BaseSecondaryIndex = _openkl.BaseSecondaryIndex
ZonemapIndex = _openkl.ZonemapIndex
BitmapIndex = _openkl.BitmapIndex
BTreeIndex = _openkl.BTreeIndex
WorkloadAutoTuner = _openkl.WorkloadAutoTuner
SelfDrivingTable = _openkl.SelfDrivingTable


def global_telemetry() -> QueryTelemetryCollector:
    """Return the global query telemetry collector singleton."""
    return QueryTelemetryCollector.instance()


class TunerAccessor:
    """DataFrame accessor for workload auto-tuning and self-driving secondary indices."""

    def __init__(self, df):
        self._df = df
        raw_name = df.__dict__.get("name")
        tbl_name = raw_name if isinstance(raw_name, str) and raw_name else "default"
        sdt = df.__dict__.get("_sdt")
        if sdt is None:
            sdt = SelfDrivingTable(df._tbl, tbl_name)
            df.__dict__["_sdt"] = sdt
        self._sdt = sdt

    def record_filter(self, col: str, op: str, selectivity: float, runtime_ms: float = 0.5):
        """Record a filter query trace on a column."""
        QueryTelemetryCollector.instance().record_filter(
            self._sdt.table_name, col, op, selectivity, runtime_ms
        )

    def record_scan(self, col: str, rows: int, runtime_ms: float = 1.0):
        """Record a scan query trace on a column."""
        QueryTelemetryCollector.instance().record_scan(
            self._sdt.table_name, col, rows, runtime_ms
        )

    def recommend_indices(self, min_utility: float = 1.0) -> List[IndexRecommendation]:
        """Analyze workload telemetry and recommend top secondary indices."""
        return WorkloadAutoTuner.recommend_indices(self._df._tbl, min_utility, self._sdt.table_name)

    def recommend_sort_key(self) -> str:
        """Identify the primary sorting column that maximizes overall pruning benefits."""
        return WorkloadAutoTuner.recommend_sort_key(self._df._tbl, self._sdt.table_name)

    def create_index(self, col: str, index_type: Union[str, IndexType] = "zonemap"):
        """Explicitly build and attach a secondary index to the DataFrame."""
        if isinstance(index_type, str):
            itype = string_to_index_type(index_type)
        else:
            itype = index_type

        c = self._df[col]._col
        if itype == IndexType.Zonemap:
            self._sdt.add_index(ZonemapIndex(c, 1024))
        elif itype == IndexType.Bitmap:
            self._sdt.add_index(BitmapIndex(c))
        elif itype == IndexType.BTree:
            self._sdt.add_index(BTreeIndex(c))
        else:
            raise ValueError(f"Unsupported index type: {index_type}")

    def has_index(self, col: str) -> bool:
        """Check if a secondary index is attached to the column."""
        return self._sdt.has_index(col)

    def indexed_columns(self) -> List[str]:
        """List all indexed columns on this DataFrame."""
        return self._sdt.indexed_columns

    def auto_tune(self, min_utility: float = 1.0) -> int:
        """Autonomously tune the DataFrame by building high-utility recommended indices."""
        return self._sdt.auto_tune(min_utility)

    def indexed_filter(self, col: str, op: str, val: float):
        """Filter DataFrame using secondary index acceleration."""
        from ..core.dataframe import DataFrame
        res_tbl = self._sdt.indexed_filter(col, op, float(val))
        return DataFrame(res_tbl)
