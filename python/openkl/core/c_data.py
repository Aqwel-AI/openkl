"""
Zero-Copy Arrow C Data Interface and PyCapsule Bridge for OpenKL.

Implements the Apache Arrow C Data Interface and C Stream Interface
PyCapsule protocols (__arrow_c_array__ and __arrow_c_stream__) for zero-overhead,
bidirectional data exchange with PyArrow, Polars, DuckDB, Pandas 2.0+, and other Arrow engines.
"""

from typing import Union, Tuple, Any
from .. import _openkl
from .dataframe import DataFrame
from .series import Series


def _parse_device(device: str) -> _openkl.DeviceType:
    d = str(device).lower()
    if d == "cpu":
        return _openkl.DeviceType.CPU
    elif d in ("metal", "mps", "gpu"):
        return _openkl.DeviceType.Metal
    elif d == "cuda":
        return _openkl.DeviceType.CUDA
    return _openkl.DeviceType.Auto


def to_c_array(obj: Union[DataFrame, Series]) -> Tuple[Any, Any]:
    """
    Export an OpenKL Series or DataFrame to Arrow C Data capsules.
    Returns (schema_capsule, array_capsule).
    """
    if isinstance(obj, Series):
        return _openkl.export_column_to_c_capsule(obj._col)
    elif isinstance(obj, DataFrame):
        return _openkl.export_table_to_c_array_capsule(obj._tbl)
    raise TypeError(f"Expected OpenKL DataFrame or Series, got {type(obj)}")


def from_c_array(schema_capsule: Any, array_capsule: Any, device: str = "cpu") -> Union[DataFrame, Series]:
    """
    Import an OpenKL DataFrame or Series from Arrow C Data capsules.
    """
    dev = _parse_device(device)
    if _openkl.is_arrow_schema_struct(schema_capsule):
        tbl = _openkl.import_table_from_c_array_capsule(schema_capsule, array_capsule, dev)
        return DataFrame(tbl)
    else:
        col = _openkl.import_column_from_c_capsule(schema_capsule, array_capsule, dev)
        return Series(col)


def to_c_stream(obj: Union[DataFrame, Series]) -> Any:
    """
    Export an OpenKL DataFrame or Series to an Arrow C Stream capsule.
    Returns stream_capsule.
    """
    if isinstance(obj, DataFrame):
        return _openkl.export_table_to_c_stream_capsule(obj._tbl)
    elif isinstance(obj, Series):
        df = obj.to_frame()
        return _openkl.export_table_to_c_stream_capsule(df._tbl)
    raise TypeError(f"Expected OpenKL DataFrame or Series, got {type(obj)}")


def from_c_stream(stream_capsule: Any, device: str = "cpu") -> DataFrame:
    """
    Import an OpenKL DataFrame from an Arrow C Stream capsule.
    """
    dev = _parse_device(device)
    tbl = _openkl.import_table_from_c_stream_capsule(stream_capsule, dev)
    return DataFrame(tbl)


def from_arrow(obj: Any, device: str = "cpu") -> Union[DataFrame, Series]:
    """
    Import an Arrow-compatible object into an OpenKL DataFrame or Series.
    Producer buffers are copied into OpenKL-owned storage before release.
    Supports PyArrow (Table, RecordBatch, Array, ChunkedArray), Polars (DataFrame, Series),
    DuckDB, and any object implementing __arrow_c_stream__ or __arrow_c_array__.
    """
    dev = _parse_device(device)

    # 1. Prefer Arrow C Stream protocol (__arrow_c_stream__) for tabular data
    if hasattr(obj, "__arrow_c_stream__"):
        stream_cap = obj.__arrow_c_stream__()
        tbl = _openkl.import_table_from_c_stream_capsule(stream_cap, dev)
        return DataFrame(tbl)

    # 2. Check Arrow C Array protocol (__arrow_c_array__)
    if hasattr(obj, "__arrow_c_array__"):
        schema_cap, array_cap = obj.__arrow_c_array__()
        return from_c_array(schema_cap, array_cap, device=device)

    # 3. Fallback for PyArrow objects
    try:
        import pyarrow as pa
        if isinstance(obj, pa.ChunkedArray):
            combined = obj.combine_chunks()
            schema_cap, array_cap = combined.__arrow_c_array__()
            col = _openkl.import_column_from_c_capsule(schema_cap, array_cap, dev)
            return Series(col)
        elif isinstance(obj, pa.Table):
            stream_cap = obj.__arrow_c_stream__()
            tbl = _openkl.import_table_from_c_stream_capsule(stream_cap, dev)
            return DataFrame(tbl)
        elif isinstance(obj, pa.RecordBatch):
            schema_cap, array_cap = obj.__arrow_c_array__()
            tbl = _openkl.import_table_from_c_array_capsule(schema_cap, array_cap, dev)
            return DataFrame(tbl)
        elif isinstance(obj, pa.Array):
            schema_cap, array_cap = obj.__arrow_c_array__()
            col = _openkl.import_column_from_c_capsule(schema_cap, array_cap, dev)
            return Series(col)
    except ImportError:
        pass

    raise TypeError(f"Object of type {type(obj)} does not support Arrow PyCapsule protocol or PyArrow conversion")


def to_arrow(obj: Union[DataFrame, Series]) -> Any:
    """
    Export OpenKL DataFrame or Series to PyArrow Table or Array via zero-copy PyCapsules.
    """
    try:
        import pyarrow as pa
    except ImportError:
        raise ImportError("pyarrow is required for to_arrow()")

    if isinstance(obj, Series):
        return pa.array(obj)
    elif isinstance(obj, DataFrame):
        return pa.table(obj)
    raise TypeError(f"Expected OpenKL DataFrame or Series, got {type(obj)}")
