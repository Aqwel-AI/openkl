"""Multi-GPU Parallelism and Hardware Device Orchestration for OpenKL.

Provides multi-accelerator discovery, multi-stream parallel execution
across Metal/CUDA devices, and table scatter/gather data parallelism.
"""

from typing import List, Dict, Any, Optional
from .._openkl import (
    get_available_devices as _get_available_devices,
    get_accelerator_count as _get_accelerator_count,
    multi_device_sum as _multi_device_sum,
    multi_device_add as _multi_device_add,
    scatter_table as _scatter_table,
    gather_tables as _gather_tables,
    Table,
)


def get_available_devices() -> List[Dict[str, Any]]:
    """Enumerate all available computing devices (Metal GPUs, CUDA GPUs, and Host CPU)."""
    return _get_available_devices()


def get_accelerator_count() -> int:
    """Return the number of detected hardware accelerators."""
    return _get_accelerator_count()


def multi_gpu_sum(series_or_col, num_devices: int = 0) -> float:
    """Perform multi-stream parallel reduction across available devices/streams."""
    from ..core.series import Series
    col = series_or_col._col if isinstance(series_or_col, Series) else series_or_col
    return _multi_device_sum(col, num_devices)


def multi_gpu_add(series_a, series_b, num_devices: int = 0):
    """Perform multi-stream parallel element-wise addition across devices/streams."""
    from ..core.series import Series
    col_a = series_a._col if isinstance(series_a, Series) else series_a
    col_b = series_b._col if isinstance(series_b, Series) else series_b
    res_col = _multi_device_add(col_a, col_b, num_devices)
    return Series(res_col)


def scatter(df, num_devices: int) -> List[Any]:
    """Scatter a DataFrame across multiple device chunks for data-parallel execution."""
    from ..core.dataframe import DataFrame
    if not isinstance(df, DataFrame):
        raise TypeError("df must be an instance of openkl.DataFrame")
    tbl_chunks = _scatter_table(df._tbl, num_devices)
    return [DataFrame(t) for t in tbl_chunks]


def gather(dataframes: List[Any]):
    """Gather and concatenate a list of scattered DataFrames back into a single unified DataFrame."""
    from ..core.dataframe import DataFrame
    if not dataframes:
        return DataFrame({})
    tables = [df._tbl for df in dataframes if isinstance(df, DataFrame)]
    merged_table = _gather_tables(tables)
    return DataFrame(merged_table)
