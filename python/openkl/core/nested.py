"""
OpenKL Native Nested & Semi-Structured Columnar Engine (openkl.nested).

Provides first-class, zero-copy Arrow-native nested columnar layouts:
- ListColumn with contiguous child values and uint32 offsets.
- StructColumn with ordered named fields.
- Fast SIMD JSON/NDJSON parsing.
- Vectorized .list and .struct expression accessors.
- DataFrame unnesting.
"""

from typing import List, Optional, Union, Sequence, Any, Dict
import os
from .. import _openkl
DataType = _openkl.DataType
DeviceType = _openkl.DeviceType

# Re-export native C++ bindings
ListColumn = _openkl.ListColumn
StructColumn = _openkl.StructColumn


class ListAccessor:
    """Polars-parity Series accessor for nested List columns (`s.list`)."""

    def __init__(self, series_or_list_col):
        if isinstance(series_or_list_col, ListColumn):
            self._lcol = series_or_list_col
        elif hasattr(series_or_list_col, "_list_col") and series_or_list_col._list_col is not None:
            self._lcol = series_or_list_col._list_col
        else:
            # Try to build from strings / Python lists
            data = []
            s = series_or_list_col
            for i in range(len(s)):
                v = s.iloc[i]
                if isinstance(v, (list, tuple)):
                    data.append([str(x) for x in v])
                elif isinstance(v, str):
                    # parse comma-separated or bracketed string
                    raw = v.strip().lstrip("[").rstrip("]").strip()
                    parts = [p.strip().strip("'\"") for p in raw.split(",") if p.strip()] if raw else []
                    data.append(parts)
                else:
                    data.append([str(v)])
            self._lcol = ListColumn.from_strings(getattr(s, "name", "list") or "list", data)

    def lengths(self):
        """Return the number of elements in each list as an integer Series."""
        from .series import Series
        return Series(self._lcol.lengths(), name=f"{self._lcol.name}.len")

    def len(self):
        """Alias for lengths()."""
        return self.lengths()

    def get(self, index: int):
        """Retrieve the element at index from each list."""
        from .series import Series
        return Series(self._lcol.get(int(index)), name=f"{self._lcol.name}.item")

    def contains(self, target: Any):
        """Check if target element is present in each list."""
        from .series import Series
        if isinstance(target, int):
            return Series(self._lcol.contains_int(target), name=f"{self._lcol.name}.contains")
        elif isinstance(target, float):
            return Series(self._lcol.contains_double(target), name=f"{self._lcol.name}.contains")
        else:
            return Series(self._lcol.contains_string(str(target)), name=f"{self._lcol.name}.contains")

    def slice(self, offset: int, length: int):
        """Extract a subslice of elements from each list."""
        sliced = self._lcol.slice(int(offset), int(length))
        return sliced

    def sum(self):
        """Sum all elements per list row."""
        from .series import Series
        return Series(self._lcol.sum(), name=f"{self._lcol.name}.sum")

    def mean(self):
        """Compute the average of all elements per list row."""
        from .series import Series
        return Series(self._lcol.mean(), name=f"{self._lcol.name}.mean")

    def min(self):
        """Compute the minimum element per list row."""
        from .series import Series
        return Series(self._lcol.min(), name=f"{self._lcol.name}.min")

    def max(self):
        """Compute the maximum element per list row."""
        from .series import Series
        return Series(self._lcol.max(), name=f"{self._lcol.name}.max")


class StructAccessor:
    """Polars-parity Series accessor for Struct columns (`s.struct`)."""

    def __init__(self, struct_col):
        self._scol = struct_col

    def field(self, name: str):
        """Extract a child field by name as a Series."""
        from .series import Series
        return Series(self._scol.field(str(name)), name=name)

    @property
    def fields(self) -> List[str]:
        """List of field names in this struct."""
        return self._scol.field_names

    def unnest(self, prefix: str = ""):
        """Unnest all fields into a new DataFrame."""
        from .dataframe import DataFrame
        return DataFrame(self._scol.unnest(str(prefix)))


def parse_ndjson(json_text: str):
    """Parse newline-delimited JSON or JSON array into an OpenKL DataFrame."""
    tbl = _openkl.parse_ndjson(str(json_text))
    from .dataframe import DataFrame
    return DataFrame(tbl)


def read_json(filepath_or_buffer: str):
    """Read JSON or NDJSON file from disk into an OpenKL DataFrame."""
    if os.path.exists(filepath_or_buffer):
        tbl = _openkl.read_json_file(str(filepath_or_buffer))
        from .dataframe import DataFrame
        return DataFrame(tbl)
    else:
        return parse_ndjson(filepath_or_buffer)


def read_ndjson(filepath_or_buffer: str):
    """Alias for read_json."""
    return read_json(filepath_or_buffer)


def unnest(df, columns: Union[str, Sequence[str]], prefix: str = ""):
    """Unnest one or more Struct columns in a DataFrame."""
    from .dataframe import DataFrame
    cols_to_unnest = [columns] if isinstance(columns, str) else list(columns)
    cur_df = df
    for c in cols_to_unnest:
        if hasattr(cur_df, "_struct_cols") and c in cur_df._struct_cols:
            scol = cur_df._struct_cols[c]
            tbl = _openkl.unnest_struct(cur_df._tbl, scol, prefix)
            cur_df = DataFrame(tbl)
        elif hasattr(cur_df[c], "struct"):
            scol = cur_df[c].struct._scol
            tbl = _openkl.unnest_struct(cur_df._tbl, scol, prefix)
            cur_df = DataFrame(tbl)
    return cur_df
