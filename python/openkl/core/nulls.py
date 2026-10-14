"""
OpenKL Vectorized Missing Data Imputation, Null Propagation & Masking Engine (Phase 56)
Provides Polars and Pandas missing data parity:
- Fast Arrow bitmask null checks: is_null(), is_not_null(), null_count()
- Multi-strategy imputation: fill_null(value=..., strategy="forward"|"backward"|"mean"|"min"|"max"|"zero")
- Row pruning: drop_nulls(subset=...)
"""

from typing import Union, List, Optional, Any
import numpy as np

from .. import _openkl


def is_null(obj: Any) -> Any:
    """
    Return a boolean mask (Series or DataFrame) indicating null elements.
    """
    from .series import Series
    from .dataframe import DataFrame

    if isinstance(obj, Series):
        res_col = _openkl.is_null(obj._col)
        return Series(res_col, name=obj.name, device=obj.device)
    elif isinstance(obj, DataFrame):
        data = {}
        for c in obj.columns:
            res_col = _openkl.is_null(obj[c]._col)
            data[c] = Series(res_col, name=c, device=obj.device)
        return DataFrame(data, device=obj.device)
    raise TypeError(f"Expected Series or DataFrame, got {type(obj)}")


def is_not_null(obj: Any) -> Any:
    """
    Return a boolean mask (Series or DataFrame) indicating valid (non-null) elements.
    """
    from .series import Series
    from .dataframe import DataFrame

    if isinstance(obj, Series):
        res_col = _openkl.is_not_null(obj._col)
        return Series(res_col, name=obj.name, device=obj.device)
    elif isinstance(obj, DataFrame):
        data = {}
        for c in obj.columns:
            res_col = _openkl.is_not_null(obj[c]._col)
            data[c] = Series(res_col, name=c, device=obj.device)
        return DataFrame(data, device=obj.device)
    raise TypeError(f"Expected Series or DataFrame, got {type(obj)}")


def null_count(obj: Any) -> Union[int, dict]:
    """
    Return the number of null elements in a Series, or a dict of counts per column in a DataFrame.
    """
    from .series import Series
    from .dataframe import DataFrame

    if isinstance(obj, Series):
        return _openkl.null_count(obj._col)
    elif isinstance(obj, DataFrame):
        return {c: _openkl.null_count(obj[c]._col) for c in obj.columns}
    raise TypeError(f"Expected Series or DataFrame, got {type(obj)}")


def fill_null(obj: Any, value: Optional[Any] = None, strategy: Optional[str] = None, method: Optional[str] = None) -> Any:
    """
    Fill null values with a scalar value or strategy ('forward', 'backward', 'mean', 'min', 'max', 'zero').
    Accepts 'method' as alias for 'strategy' for Pandas compatibility.
    """
    from .series import Series
    from .dataframe import DataFrame

    if method is not None and strategy is None:
        strategy = method

    if value is not None and strategy is not None:
        raise ValueError("Cannot specify both 'value' and 'strategy' in fill_null")
    if value is None and strategy is None:
        raise ValueError("Must specify either 'value' or 'strategy' in fill_null")

    if isinstance(obj, Series):
        if strategy is not None:
            res_col = _openkl.fill_null_strategy(obj._col, str(strategy).lower())
        elif isinstance(value, str):
            res_col = _openkl.fill_null_string(obj._col, value)
        else:
            res_col = _openkl.fill_null_scalar(obj._col, float(value))
        return Series(res_col, name=obj.name, device=obj.device)

    elif isinstance(obj, DataFrame):
        data = {}
        for c in obj.columns:
            s = obj[c]
            if strategy is not None:
                res_col = _openkl.fill_null_strategy(s._col, str(strategy).lower())
            elif isinstance(value, dict):
                col_val = value.get(c, None)
                if col_val is not None:
                    if isinstance(col_val, str):
                        res_col = _openkl.fill_null_string(s._col, col_val)
                    else:
                        res_col = _openkl.fill_null_scalar(s._col, float(col_val))
                else:
                    res_col = s._col
            elif isinstance(value, str):
                res_col = _openkl.fill_null_string(s._col, value)
            else:
                res_col = _openkl.fill_null_scalar(s._col, float(value))
            data[c] = Series(res_col, name=c, device=obj.device)
        return DataFrame(data, device=obj.device)

    raise TypeError(f"Expected Series or DataFrame, got {type(obj)}")


def drop_nulls(obj: Any, subset: Optional[Union[str, List[str]]] = None) -> Any:
    """
    Drop rows containing null values.
    """
    from .series import Series
    from .dataframe import DataFrame

    if isinstance(obj, Series):
        res_col = _openkl.drop_nulls_column(obj._col)
        return Series(res_col, name=obj.name, device=obj.device)
    elif isinstance(obj, DataFrame):
        if isinstance(subset, str):
            subset = [subset]
        elif subset is None:
            subset = []
        res_tbl = _openkl.drop_nulls_table(obj._tbl, subset)
        return DataFrame(res_tbl, device=obj.device)
    raise TypeError(f"Expected Series or DataFrame, got {type(obj)}")


def set_null_mask(s: Any, mask: Any) -> Any:
    """
    Set null bitmap mask on a Series.
    mask: list of booleans or Series (True = null, False = valid).
    """
    from .series import Series
    if not isinstance(s, Series):
        raise TypeError(f"Expected Series, got {type(s)}")
    if isinstance(mask, list):
        mask_s = Series([1 if m else 0 for m in mask], dtype=_openkl.DataType.UInt8)
    elif isinstance(mask, Series):
        mask_s = mask
    else:
        mask_s = Series(list(mask), dtype=_openkl.DataType.UInt8)
    res_col = _openkl.set_null_mask(s._col, mask_s._col)
    return Series(res_col, name=s.name, device=s.device)

