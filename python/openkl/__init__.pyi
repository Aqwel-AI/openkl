"""
Type stubs for OpenKL top-level module.
PEP 484 / PEP 561 compliance for IDE autocompletion and static type checkers.
"""
from typing import Any, Dict, List, Optional, Sequence, Tuple, TypedDict, Union, overload
import numpy as np
from .storage.dataset import DiskDataset as DiskDataset
from .analytics.custom import (
    CleaningPipeline as CleaningPipeline,
    WorkflowReport as WorkflowReport,
    WorkflowHistory as WorkflowHistory,
    BaselineMonitor as BaselineMonitor,
    PartitionRollup as PartitionRollup,
    ApprovedMatches as ApprovedMatches,
    MatchReview as MatchReview,
    DatasetManifest as DatasetManifest,
    DatasetRecipe as DatasetRecipe,
    OpenKLFeatureTransformer as OpenKLFeatureTransformer,
)

from .core.dataframe import (
    DataFrame as DataFrame,
    DataFrameGroupBy as DataFrameGroupBy,
    SeriesGroupBy as SeriesGroupBy,
    Vector as Vector,
)
from .core.series import Series as Series
from .memory import AllocationBudget as AllocationBudget
from .device_context import DeviceContext as DeviceContext, device as device
from .profiler import ProfileSession as ProfileSession, profile as profile
from .analytics.expr import Expr as Expr, col as col, lit as lit, when as when
from .analytics.lazy import LazyFrame as LazyFrame
from .analytics.expr import (
    register_expression_plugin as register_expression_plugin,
    unregister_expression_plugin as unregister_expression_plugin,
    plugin_expr as plugin_expr,
)

class BackendInfo(TypedDict):
    active_backend: str
    metal_available: bool
    cuda_available: bool
    hip_available: bool
    cpu_simd: bool
    device_info: str
    zero_copy_support: bool

def backend_info() -> BackendInfo: ...
def is_metal_available() -> bool: ...
def is_cuda_available() -> bool: ...
def is_hip_available() -> bool: ...
def get_device_info() -> str: ...

def read_csv(
    filepath: str,
    delimiter: str = ",",
    has_header: bool = True,
    columns: Optional[Sequence[str]] = None,
    usecols: Optional[Sequence[str]] = None,
    device: str = "auto"
) -> DataFrame: ...

def to_csv(df: DataFrame, filepath: str, delimiter: str = ",") -> None: ...

def read_parquet(
    filepath: str,
    columns: Optional[Sequence[str]] = None,
    device: str = "auto"
) -> DataFrame: ...

def to_parquet(df: DataFrame, filepath: str, compression: str = "snappy") -> None: ...

def scan_csv(filepath: str, delimiter: str = ",") -> LazyFrame: ...
def scan_parquet(filepath: str) -> LazyFrame: ...

def sql(query: str, **tables: Any) -> DataFrame: ...

def enable_pandas_compat(silent: bool = False) -> None: ...
def disable_pandas_compat() -> None: ...
def is_pandas_compat_enabled() -> bool: ...

__all__: List[str]

from .storage.file_profile import profile_file as profile_file
from .storage.validated_scan import write_validated_parquet as write_validated_parquet
from .storage.batches import (scan_jsonl_batches as scan_jsonl_batches,
                              write_partitioned_parquet as write_partitioned_parquet)
from .storage.typed_csv import read_csv_schema as read_csv_schema
from .storage.reconcile import read_parquet_reconciled as read_parquet_reconciled
from .analytics.scan import preview_parquet_pruning as preview_parquet_pruning
from .storage.reconcile import read_parquet_fields as read_parquet_fields
from .storage.db_batches import read_sql_batches as read_sql_batches
from .storage.excel import read_excel_sheets as read_excel_sheets
from .analytics.custom.linkage import relationship_graph as relationship_graph
from .analytics.custom.business_time import BusinessCalendar as BusinessCalendar

from . import files as files
