"""
OpenKL High-Performance Multi-Format Serialization & Zero-Copy Interop Engine
Provides seamless bi-directional zero-copy roundtripping to/from Polars, Pandas,
Apache Arrow RecordBatches, and native high-speed Feather & Arrow IPC reading and writing.
"""

import os
import io
from typing import Union, List, Optional, Any
import numpy as np

from .. import _openkl

try:
    import pyarrow as pa
    import pyarrow.feather as pa_feather
    import pyarrow.ipc as pa_ipc
    _HAS_PYARROW = True
except ImportError:
    pa = None
    pa_feather = None
    pa_ipc = None
    _HAS_PYARROW = False

try:
    import polars as pl
    _HAS_POLARS = True
except ImportError:
    pl = None
    _HAS_POLARS = False

try:
    import pandas as pd
    _HAS_PANDAS = True
except ImportError:
    pd = None
    _HAS_PANDAS = False


def _is_categorical(s: Any) -> bool:
    if hasattr(s, "dtype") and s.dtype == _openkl.DataType.Categorical:
        return True
    if getattr(s, "_is_categorical", False):
        return True
    return False


def to_polars(obj: Any) -> Any:
    """
    Zero-copy convert an OpenKL DataFrame or Series into a Polars DataFrame or Series.
    """
    if not _HAS_POLARS:
        raise ImportError("polars is required for to_polars. Please install polars.")

    from .dataframe import DataFrame
    from .series import Series
    from ..storage.io import to_arrow

    if isinstance(obj, DataFrame):
        arrow_tbl = to_arrow(obj)
        return pl.from_arrow(arrow_tbl)
    elif isinstance(obj, Series):
        if _is_categorical(obj):
            cats = obj.cat.categories
            codes = obj.cat.codes.to_numpy()
            return pl.Series(obj.name or "series", [cats[c] if 0 <= c < len(cats) else None for c in codes], dtype=pl.Categorical)
        return pl.Series(obj.name or "series", obj.to_numpy())
    raise TypeError(f"Expected OpenKL DataFrame or Series, got {type(obj)}")


def from_polars(pl_obj: Any, device: str = "auto") -> Any:
    """
    Zero-copy convert a Polars DataFrame or Series into an OpenKL DataFrame or Series.
    """
    if not _HAS_POLARS:
        raise ImportError("polars is required for from_polars. Please install polars.")

    from .dataframe import DataFrame
    from .series import Series
    from ..storage.io import from_arrow

    if isinstance(pl_obj, pl.DataFrame):
        arrow_tbl = pl_obj.to_arrow()
        return from_arrow(arrow_tbl, device=device)
    elif isinstance(pl_obj, pl.Series):
        return Series(pl_obj.to_numpy(), name=pl_obj.name, device=device)
    raise TypeError(f"Expected Polars DataFrame or Series, got {type(pl_obj)}")


def to_pandas(obj: Any) -> Any:
    """
    Convert to pandas, sharing non-null numeric buffers where possible.
    Applying validity masks to nullable columns requires a copy.
    """
    if not _HAS_PANDAS:
        raise ImportError("pandas is required for to_pandas. Please install pandas.")

    from .dataframe import DataFrame
    from .series import Series

    def values_with_nulls(series):
        values = series.to_numpy()
        mask = np.asarray(series.is_null().to_numpy(), dtype=bool)
        if not mask.any():
            return values
        if values.dtype.kind in "iu":
            prefix = "UInt" if values.dtype.kind == "u" else "Int"
            result = pd.array(values, dtype=f"{prefix}{values.dtype.itemsize * 8}")
            result[mask] = pd.NA
        elif values.dtype.kind == "b":
            result = pd.array(values, dtype="boolean")
            result[mask] = pd.NA
        else:
            result = values.copy() if values.dtype.kind in "fMm" else values.astype(object)
            result[mask] = np.nan if values.dtype.kind == "f" else np.datetime64("NaT") if values.dtype.kind == "M" else None
        return result

    if isinstance(obj, DataFrame):
        cols_dict = {}
        for c in obj.columns:
            s = obj[c]
            if _is_categorical(s):
                cats = s.cat.categories
                codes = s.cat.codes.to_numpy()
                cols_dict[c] = pd.Categorical.from_codes(codes, categories=cats, ordered=s.cat.ordered)
            else:
                cols_dict[c] = values_with_nulls(s)
        idx = getattr(obj, "_index", None)
        if callable(idx) or not isinstance(idx, (list, tuple, np.ndarray)):
            idx = None
        try:
            return pd.DataFrame(cols_dict, index=idx, copy=False)
        except TypeError:
            return pd.DataFrame(cols_dict, index=idx)
    elif isinstance(obj, Series):
        idx = getattr(obj, "_index", None)
        if callable(idx) or not isinstance(idx, (list, tuple, np.ndarray)):
            idx = None
        if _is_categorical(obj):
            cats = obj.cat.categories
            codes = obj.cat.codes.to_numpy()
            cat_data = pd.Categorical.from_codes(codes, categories=cats, ordered=obj.cat.ordered)
            return pd.Series(cat_data, index=idx, name=obj.name)
        try:
            return pd.Series(values_with_nulls(obj), index=idx, name=obj.name, copy=False)
        except TypeError:
            return pd.Series(values_with_nulls(obj), index=idx, name=obj.name)
    raise TypeError(f"Expected OpenKL DataFrame or Series, got {type(obj)}")


def from_pandas(pd_obj: Any, device: str = "auto") -> Any:
    """
    Convert a Pandas DataFrame or Series into an OpenKL DataFrame or Series.
    """
    if not _HAS_PANDAS:
        raise ImportError("pandas is required for from_pandas. Please install pandas.")

    from .dataframe import DataFrame
    from .series import Series

    if isinstance(pd_obj, pd.DataFrame):
        data_dict = {}
        for col_name in pd_obj.columns:
            s = pd_obj[col_name]
            if isinstance(s.dtype, pd.CategoricalDtype):
                cats = list(s.cat.categories)
                codes = s.cat.codes.to_numpy()
                vals = [cats[c] if 0 <= c < len(cats) else "" for c in codes]
                from .categorical import Categorical
                data_dict[col_name] = Categorical(vals, categories=cats, ordered=s.cat.ordered, name=str(col_name), device=device)
            else:
                data_dict[col_name] = s.to_numpy()
        return DataFrame(data_dict, device=device)
    elif isinstance(pd_obj, pd.Series):
        if isinstance(pd_obj.dtype, pd.CategoricalDtype):
            cats = list(pd_obj.cat.categories)
            codes = pd_obj.cat.codes.to_numpy()
            vals = [cats[c] if 0 <= c < len(cats) else "" for c in codes]
            from .categorical import Categorical
            return Categorical(vals, categories=cats, ordered=pd_obj.cat.ordered, name=str(pd_obj.name), device=device)
        idx = [str(x) for x in pd_obj.index] if not isinstance(pd_obj.index, pd.RangeIndex) else None
        return Series(pd_obj.to_numpy(), index=idx, name=str(pd_obj.name or ""), device=device)
    raise TypeError(f"Expected Pandas DataFrame or Series, got {type(pd_obj)}")


def read_ipc(source: Union[str, bytes, io.BytesIO], columns: Optional[List[str]] = None, device: str = "auto") -> Any:
    """
    Read an Apache Arrow or OpenKL IPC format stream or file into an OpenKL DataFrame.
    """
    from .dataframe import DataFrame
    from ..storage.io import from_arrow

    if isinstance(source, bytes):
        if source.startswith(b"OKIP"):
            tbl = _openkl.deserialize_table_ipc(source, _openkl.DeviceType.CPU)
            return DataFrame(tbl, device=device)
        if _HAS_PYARROW:
            reader = pa.BufferReader(source)
            try:
                arrow_tbl = pa_ipc.open_file(reader).read_all()
            except Exception:
                reader.seek(0)
                arrow_tbl = pa_ipc.open_stream(reader).read_all()
            if columns:
                arrow_tbl = arrow_tbl.select(columns)
            return from_arrow(arrow_tbl, device=device)
        tbl = _openkl.deserialize_table_ipc(source, _openkl.DeviceType.CPU)
        return DataFrame(tbl, device=device)

    if isinstance(source, (str, os.PathLike)):
        filepath = str(source)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"IPC file not found: {filepath}")

        # Check file magic bytes
        with open(filepath, "rb") as f:
            magic = f.read(4)

        if magic == b"OKIP":
            tbl = _openkl.read_table_ipc_file(filepath, _openkl.DeviceType.CPU)
            return DataFrame(tbl, device=device)

        if _HAS_PYARROW:
            try:
                reader = pa_ipc.open_file(filepath)
                arrow_tbl = reader.read_all()
            except Exception:
                reader = pa_ipc.open_stream(filepath)
                arrow_tbl = reader.read_all()
            if columns:
                arrow_tbl = arrow_tbl.select(columns)
            return from_arrow(arrow_tbl, device=device)

    if hasattr(source, "read") and _HAS_PYARROW:
        try:
            reader = pa_ipc.open_stream(source)
            arrow_tbl = reader.read_all()
        except Exception:
            reader = pa_ipc.open_file(source)
            arrow_tbl = reader.read_all()
        if columns:
            arrow_tbl = arrow_tbl.select(columns)
        return from_arrow(arrow_tbl, device=device)

    raise ValueError(f"Unsupported source for read_ipc: {type(source)}")


def to_ipc(df: Any, sink: Optional[Union[str, io.BytesIO]] = None, compression: Optional[str] = None, format: str = "file") -> Optional[bytes]:
    """
    Serialize an OpenKL DataFrame into Apache Arrow / OpenKL IPC format.
    """
    from .dataframe import DataFrame
    from ..storage.io import to_arrow

    if not isinstance(df, DataFrame):
        raise TypeError("df must be an OpenKL DataFrame")

    if sink is None:
        if _HAS_PYARROW:
            arrow_tbl = to_arrow(df)
            sink_buf = pa.BufferOutputStream()
            if format == "stream":
                with pa_ipc.new_stream(sink_buf, arrow_tbl.schema) as writer:
                    writer.write_table(arrow_tbl)
            else:
                with pa_ipc.new_file(sink_buf, arrow_tbl.schema) as writer:
                    writer.write_table(arrow_tbl)
            return sink_buf.getvalue().to_pybytes()
        return _openkl.serialize_table_ipc(df._tbl)

    if isinstance(sink, (str, os.PathLike)):
        filepath = str(sink)
        if _HAS_PYARROW:
            arrow_tbl = to_arrow(df)
            if format == "stream":
                with pa_ipc.new_stream(filepath, arrow_tbl.schema) as writer:
                    writer.write_table(arrow_tbl)
            else:
                with pa_ipc.new_file(filepath, arrow_tbl.schema) as writer:
                    writer.write_table(arrow_tbl)
        else:
            _openkl.write_table_ipc_file(df._tbl, filepath)
        return None

    if hasattr(sink, "write") and _HAS_PYARROW:
        arrow_tbl = to_arrow(df)
        if format == "stream":
            with pa_ipc.new_stream(sink, arrow_tbl.schema) as writer:
                writer.write_table(arrow_tbl)
        else:
            with pa_ipc.new_file(sink, arrow_tbl.schema) as writer:
                writer.write_table(arrow_tbl)
        return None

    raise ValueError(f"Unsupported sink for to_ipc: {type(sink)}")


def read_feather(filepath: str, columns: Optional[List[str]] = None, device: str = "auto") -> Any:
    """
    Read a Feather / Arrow format file into an OpenKL DataFrame.
    """
    if not _HAS_PYARROW:
        raise ImportError("pyarrow is required for read_feather. Please install pyarrow.")

    from ..storage.io import from_arrow
    arrow_tbl = pa_feather.read_table(str(filepath), columns=columns)
    return from_arrow(arrow_tbl, device=device)


def to_feather(df: Any, filepath: str, compression: str = "lz4") -> None:
    """
    Write an OpenKL DataFrame directly to a high-speed Feather file.
    """
    if not _HAS_PYARROW:
        raise ImportError("pyarrow is required for to_feather. Please install pyarrow.")

    from .dataframe import DataFrame
    from ..storage.io import to_arrow

    if not isinstance(df, DataFrame):
        raise TypeError("df must be an OpenKL DataFrame")

    arrow_tbl = to_arrow(df)
    pa_feather.write_feather(arrow_tbl, str(filepath), compression=compression)
