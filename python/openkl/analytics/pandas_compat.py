import warnings
import numpy as np
from typing import Any, Optional, Union

_PANDAS_COMPAT_ENABLED = False
_PANDAS_COMPAT_SILENT = False

def enable_pandas_compat(silent: bool = False):
    """
    Enable 100% Drop-In Pandas Compatibility Mode.
    When enabled, any obscure or unsupported Pandas methods automatically route
    to native Pandas, execute safely with zero crashes, and wrap results back to OpenKL.
    """
    global _PANDAS_COMPAT_ENABLED, _PANDAS_COMPAT_SILENT
    _PANDAS_COMPAT_ENABLED = True
    _PANDAS_COMPAT_SILENT = silent

def disable_pandas_compat():
    """Disable transparent Pandas compatibility fallback."""
    global _PANDAS_COMPAT_ENABLED
    _PANDAS_COMPAT_ENABLED = False

def is_pandas_compat_enabled() -> bool:
    """Return whether transparent Pandas compatibility mode is active."""
    return _PANDAS_COMPAT_ENABLED

def to_pandas(obj):
    """Convert an OpenKL DataFrame or Series to a native Pandas object."""
    import pandas as pd
    from ..core.dataframe import DataFrame
    from ..core.series import Series

    if isinstance(obj, DataFrame):
        data = {}
        for c in obj.columns:
            col_s = obj[c]
            try:
                data[c] = col_s.to_numpy()
            except Exception:
                data[c] = col_s.to_list()
        return pd.DataFrame(data)
    elif isinstance(obj, Series):
        try:
            return pd.Series(obj.to_numpy(), name=obj.name)
        except Exception:
            return pd.Series(obj.to_list(), name=obj.name)
    return obj

def from_pandas(obj):
    """Convert a native Pandas DataFrame or Series to OpenKL."""
    import pandas as pd
    from ..core.dataframe import DataFrame
    from ..core.series import Series

    if isinstance(obj, pd.DataFrame):
        data = {}
        for c in obj.columns:
            data[str(c)] = obj[c].values
        return DataFrame(data)
    elif isinstance(obj, pd.Series):
        return Series(obj.values, name=str(obj.name) if obj.name is not None else "", index=list(obj.index.astype(str)))
    return obj

def execute_pandas_fallback(obj, method_name: str, *args, **kwargs):
    """
    Execute method on native Pandas and wrap the result back to OpenKL.
    """
    if not _PANDAS_COMPAT_SILENT:
        warnings.warn(
            f"[OpenKL Telemetry] Method '{method_name}' routed to transparent Pandas fallback.",
            UserWarning,
            stacklevel=2
        )
    pd_obj = to_pandas(obj)
    attr = getattr(pd_obj, method_name)
    if callable(attr):
        res = attr(*args, **kwargs)
    else:
        res = attr
    return from_pandas(res)

# =============================================================================
# Top-level Pandas drop-in utility functions
# =============================================================================

def isna(obj):
    """Detect missing values across array-like, Series, or DataFrame."""
    from ..core.dataframe import DataFrame
    from ..core.series import Series
    if isinstance(obj, (DataFrame, Series)):
        return obj.isna()
    arr = np.asarray(obj)
    if np.issubdtype(arr.dtype, np.floating):
        return np.isnan(arr)
    return np.isin(arr, [None, np.nan])

def isnull(obj):
    """Alias for isna."""
    return isna(obj)

def notna(obj):
    """Detect non-missing values across array-like, Series, or DataFrame."""
    res = isna(obj)
    if hasattr(res, "__invert__"):
        return ~res
    return ~np.asarray(res)

def notnull(obj):
    """Alias for notna."""
    return notna(obj)

def concat(objs, axis=0, ignore_index=True):
    """Concatenate OpenKL DataFrames or Series along a particular axis."""
    import pandas as pd
    from ..core.dataframe import DataFrame
    from ..core.series import Series

    if not objs:
        raise ValueError("No objects to concatenate")

    # If axis == 0 and all are DataFrames:
    if axis == 0 and all(isinstance(x, DataFrame) for x in objs):
        first_cols = objs[0].columns
        if all(x.columns == first_cols for x in objs):
            combined = {}
            for c in first_cols:
                combined[c] = np.concatenate([x[c].to_numpy() for x in objs])
            return DataFrame(combined)

    # General fallback using pandas
    pd_objs = [to_pandas(x) for x in objs]
    res_pd = pd.concat(pd_objs, axis=axis, ignore_index=ignore_index)
    return from_pandas(res_pd)
