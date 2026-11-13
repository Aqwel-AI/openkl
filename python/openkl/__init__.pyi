"""
Type stubs for OpenKL top-level module.
PEP 484 / PEP 561 compliance for IDE autocompletion and static type checkers.
"""
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union, overload
import numpy as np
from .storage.dataset import DiskDataset as DiskDataset
from .analytics.custom import (
    CleaningPipeline as CleaningPipeline,
    WorkflowReport as WorkflowReport,
    WorkflowHistory as WorkflowHistory,
    BaselineMonitor as BaselineMonitor,
)

from .dataframe import DataFrame as DataFrame
from .series import Series as Series
from .expr import Expr as Expr, col as col, lit as lit, when as when
from .lazy import LazyFrame as LazyFrame

def backend_info() -> Dict[str, Any]: ...
def is_metal_available() -> bool: ...
def is_cuda_available() -> bool: ...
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

def sql(query: str, caller_scope: Optional[Dict[str, Any]] = None) -> DataFrame: ...

def enable_pandas_compat(silent: bool = False) -> None: ...
def disable_pandas_compat() -> None: ...
def is_pandas_compat_enabled() -> bool: ...

__all__: List[str]
