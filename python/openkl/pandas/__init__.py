"""
OpenKL Pandas-compatible API:
    import openkl.pandas as pd
"""
from ..core.dataframe import DataFrame
from ..core.series import Series
from ..storage.io import read_csv, read_parquet
from ..analytics.pandas_compat import (
    enable_pandas_compat,
    disable_pandas_compat,
    isna,
    isnull,
    notna,
    notnull,
    concat,
    to_pandas,
    from_pandas
)
def merge(left, right, *args, **kwargs):
    if hasattr(left, "merge"):
        return left.merge(right, *args, **kwargs)
    from .. import merge as _merge
    return _merge(left, right, *args, **kwargs)

# Enable compatibility mode by default when imported through openkl.pandas
enable_pandas_compat(silent=True)

__all__ = [
    "DataFrame",
    "Series",
    "read_csv",
    "read_parquet",
    "concat",
    "merge",
    "isna",
    "isnull",
    "notna",
    "notnull",
    "enable_pandas_compat",
    "disable_pandas_compat",
    "to_pandas",
    "from_pandas",
]
