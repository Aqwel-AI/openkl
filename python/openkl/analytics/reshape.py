"""
OpenKL High-Performance Data Reshaping, Pivoting & Unpivoting Engine (openkl.reshape).

DataFrame reshaping: pivot, pivot_table, melt, unpivot, crosstab, and explode.
Results are new columns; inputs are not modified.
"""

from typing import List, Optional, Union, Sequence, Any
from .. import _openkl


def melt(df,
         id_vars: Optional[Union[str, Sequence[str]]] = None,
         value_vars: Optional[Union[str, Sequence[str]]] = None,
         var_name: str = "variable",
         value_name: str = "value"):
    """Unpivot a DataFrame from wide to long format."""
    ids: List[str] = []
    if id_vars is not None:
        ids = [id_vars] if isinstance(id_vars, str) else list(id_vars)

    vals: List[str] = []
    if value_vars is not None:
        vals = [value_vars] if isinstance(value_vars, str) else list(value_vars)

    tbl = _openkl.melt(df._tbl, ids, vals, str(var_name), str(value_name))
    from ..core.dataframe import DataFrame
    return DataFrame(tbl)


def unpivot(df,
            index=None,
            on=None,
            variable_name: str = "variable",
            value_name: str = "value",
            id_vars=None,
            value_vars=None,
            var_name: Optional[str] = None):
    """Polars-compatible unpivot / melt method."""
    actual_index = index if index is not None else id_vars
    actual_on = on if on is not None else value_vars
    actual_var_name = var_name if var_name is not None else variable_name
    return melt(df, id_vars=actual_index, value_vars=actual_on, var_name=actual_var_name, value_name=value_name)


def pivot_table(df,
                index: str,
                columns: str,
                values: str,
                aggfunc: str = "mean",
                fill_value: float = 0.0):
    """Create a spreadsheet-style pivot table as a DataFrame."""
    agg_str = str(aggfunc).lower()
    tbl = _openkl.pivot_table(df._tbl, str(index), str(columns), str(values), agg_str, float(fill_value))
    from ..core.dataframe import DataFrame
    return DataFrame(tbl)


def pivot(df,
          index: str,
          columns: str,
          values: str,
          fill_value: float = 0.0):
    """Reshape data based on column values (equivalent to pivot_table with first/mean)."""
    return pivot_table(df, index=index, columns=columns, values=values, aggfunc="mean", fill_value=fill_value)


def crosstab(index,
             columns,
             margins: bool = False,
             margins_name: str = "All"):
    """Compute a simple cross tabulation (frequency contingency table) of two Series or columns."""
    from ..core.dataframe import DataFrame
    # Check if index and columns are Series
    if hasattr(index, "_col") and hasattr(columns, "_col"):
        idx_name = getattr(index, "name", "row") or "row"
        col_name = getattr(columns, "name", "col") or "col"
        temp_df = DataFrame({idx_name: index, col_name: columns})
        tbl = _openkl.crosstab(temp_df._tbl, idx_name, col_name, bool(margins), str(margins_name))
        return DataFrame(tbl)
    elif isinstance(index, str) and isinstance(columns, str) and hasattr(margins, "_tbl"):
        # Called as crosstab(df, "col1", "col2")
        tbl = _openkl.crosstab(margins._tbl, index, columns, False, margins_name)
        return DataFrame(tbl)
    else:
        raise TypeError("crosstab expects Series or Column objects for index and columns")


def explode(df, column: str, delimiter: str = ","):
    """Explode a delimited string or list column into multiple rows."""
    tbl = _openkl.explode(df._tbl, str(column), str(delimiter))
    from ..core.dataframe import DataFrame
    return DataFrame(tbl)


class ReshapeAccessor:
    """DataFrame accessor for Reshaping, Pivoting and Unpivoting operations (`df.reshape`)."""

    def __init__(self, df):
        self._df = df

    def melt(self, id_vars=None, value_vars=None, var_name="variable", value_name="value"):
        return melt(self._df, id_vars=id_vars, value_vars=value_vars, var_name=var_name, value_name=value_name)

    def unpivot(self, index=None, on=None, variable_name="variable", value_name="value"):
        return unpivot(self._df, id_vars=index, value_vars=on, var_name=variable_name, value_name=value_name)

    def pivot(self, index: str, columns: str, values: str, fill_value: float = 0.0):
        return pivot(self._df, index=index, columns=columns, values=values, fill_value=fill_value)

    def pivot_table(self, index: str, columns: str, values: str, aggfunc: str = "mean", fill_value: float = 0.0):
        return pivot_table(self._df, index=index, columns=columns, values=values, aggfunc=aggfunc, fill_value=fill_value)

    def explode(self, column: str, delimiter: str = ","):
        return explode(self._df, column=column, delimiter=delimiter)

