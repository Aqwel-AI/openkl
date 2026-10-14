"""
OpenKL Hierarchical Indexing, Multi-Level Slicing & Pivot Stacking (Phase 58)
Provides full Pandas MultiIndex parity:
- Hierarchical tuple and array indices: MultiIndex.from_tuples, MultiIndex.from_arrays, MultiIndex.from_product
- Cross-section extraction: df.xs(key, level=...)
- Dimensional pivoting: df.unstack(level=...), df.stack(columns=...)
"""

from typing import Union, List, Tuple, Optional, Any, Sequence
import itertools
from .. import _openkl


class MultiIndex:
    """
    Hierarchical multi-level index for OpenKL DataFrame and Series.
    """
    def __init__(self, native_idx: Any = None):
        if native_idx is not None and isinstance(native_idx, _openkl.NativeMultiIndex):
            self._idx = native_idx
        else:
            self._idx = _openkl.NativeMultiIndex()

    @classmethod
    def from_tuples(cls, tuples: Sequence[Sequence[Any]], names: Optional[List[str]] = None) -> "MultiIndex":
        str_tuples = [[str(x) for x in t] for t in tuples]
        names_list = [str(n) for n in names] if names else []
        native = _openkl.NativeMultiIndex.from_tuples(str_tuples, names_list)
        return cls(native)

    @classmethod
    def from_arrays(cls, arrays: Sequence[Sequence[Any]], names: Optional[List[str]] = None) -> "MultiIndex":
        str_arrays = [[str(x) for x in arr] for arr in arrays]
        names_list = [str(n) for n in names] if names else []
        native = _openkl.NativeMultiIndex.from_arrays(str_arrays, names_list)
        return cls(native)

    @classmethod
    def from_product(cls, iterables: Sequence[Sequence[Any]], names: Optional[List[str]] = None) -> "MultiIndex":
        tuples = list(itertools.product(*iterables))
        return cls.from_tuples(tuples, names=names)

    def __len__(self) -> int:
        return self._idx.length()

    @property
    def names(self) -> List[str]:
        return list(self._idx.names())

    @property
    def nlevels(self) -> int:
        return self._idx.nlevels()

    def get_level_values(self, level: Union[int, str]) -> List[str]:
        if isinstance(level, str):
            if level in self.names:
                level_idx = self.names.index(level)
            else:
                raise KeyError(f"Level '{level}' not found in MultiIndex names {self.names}")
        else:
            level_idx = int(level)
        return list(self._idx.get_level(level_idx))

    def to_tuples(self) -> List[Tuple[str, ...]]:
        return [tuple(self._idx.get_tuple(i)) for i in range(len(self))]

    def __getitem__(self, idx: int) -> Tuple[str, ...]:
        return tuple(self._idx.get_tuple(idx))

    def __repr__(self) -> str:
        tuples = self.to_tuples()
        preview = tuples[:5]
        return f"MultiIndex({preview}{'...' if len(tuples) > 5 else ''}, names={self.names})"


def xs(df: Any, key: Any, level: Union[int, str] = 0) -> Any:
    """
    Extract a cross-section from DataFrame with a MultiIndex.
    """
    from .dataframe import DataFrame

    if not isinstance(df, DataFrame):
        raise TypeError("df must be an OpenKL DataFrame")
    if not hasattr(df, "_multiindex") or df._multiindex is None:
        raise ValueError("DataFrame does not have a MultiIndex")

    mi: MultiIndex = df._multiindex
    if isinstance(level, str):
        if level in mi.names:
            level_idx = mi.names.index(level)
        else:
            raise KeyError(f"Level '{level}' not found in MultiIndex names")
    else:
        level_idx = int(level)

    res_tbl, res_idx = _openkl.multiindex_xs(df._tbl, mi._idx, str(key), level_idx)
    res_df = DataFrame(res_tbl, device=df._device)
    res_df._multiindex = MultiIndex(res_idx)
    return res_df


def unstack(df: Any, level: Union[int, str] = -1) -> Any:
    """
    Pivot a level of the MultiIndex into columns.
    """
    from .dataframe import DataFrame

    if not isinstance(df, DataFrame):
        raise TypeError("df must be an OpenKL DataFrame")
    if not hasattr(df, "_multiindex") or df._multiindex is None:
        raise ValueError("DataFrame does not have a MultiIndex")

    mi: MultiIndex = df._multiindex
    if isinstance(level, str):
        level_idx = mi.names.index(level)
    else:
        level_idx = int(level)
        if level_idx < 0:
            level_idx += mi.nlevels

    res_tbl, res_idx = _openkl.multiindex_unstack(df._tbl, mi._idx, level_idx)
    res_df = DataFrame(res_tbl, device=df._device)
    res_df._multiindex = MultiIndex(res_idx)
    return res_df


def stack(df: Any, columns: Optional[List[str]] = None) -> Any:
    """
    Pivot specified columns into the innermost level of the MultiIndex.
    """
    from .dataframe import DataFrame

    if not isinstance(df, DataFrame):
        raise TypeError("df must be an OpenKL DataFrame")

    cols_to_stack = columns if columns is not None else df.columns
    if not hasattr(df, "_multiindex") or df._multiindex is None:
        # Create default 1-level index from row numbers
        native_idx = _openkl.NativeMultiIndex.from_tuples([[str(i)] for i in range(len(df))], ["row"])
        mi = MultiIndex(native_idx)
    else:
        mi = df._multiindex

    res_tbl, res_idx = _openkl.multiindex_stack(df._tbl, mi._idx, cols_to_stack)
    res_df = DataFrame(res_tbl, device=df._device)
    res_df._multiindex = MultiIndex(res_idx)
    return res_df
