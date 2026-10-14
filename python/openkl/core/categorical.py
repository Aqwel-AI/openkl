"""
OpenKL Categorical & Dictionary-Encoded Columnar Engine (openkl.categorical)

Provides memory-efficient, dictionary-encoded categorical series with:
- Integer codes mapped to unique string categories
- Polars & Pandas parity .cat accessor
- Category reordering, addition, removal, and custom ordering
- Fast array-indexed groupby aggregations
"""

from typing import Optional, Sequence, Any, List, Union
import numpy as np
from .. import _openkl


class CategoricalDtype:
    """
    Pandas/Polars parity categorical data type specification.
    """
    def __init__(self, categories: Optional[Sequence[str]] = None, ordered: bool = False):
        self._categories = list(categories) if categories is not None else None
        self._ordered = bool(ordered)

    @property
    def categories(self) -> Optional[List[str]]:
        return self._categories

    @property
    def ordered(self) -> bool:
        return self._ordered

    def __repr__(self) -> str:
        if self._categories is not None:
            return f"CategoricalDtype(categories={self._categories}, ordered={self._ordered})"
        return f"CategoricalDtype(ordered={self._ordered})"

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, CategoricalDtype):
            return self._categories == other._categories and self._ordered == other._ordered
        if isinstance(other, str) and other.lower() in ("category", "categorical"):
            return True
        return False


class CategoricalAccessor:
    """
    Vectorized categorical accessor for OpenKL Series (`s.cat`).
    Provides full Pandas & Polars API parity.
    """
    def __init__(self, series):
        self._s = series

    @property
    def categories(self) -> List[str]:
        """Return the category labels as a Python list."""
        return list(self._s._col.categories)

    @property
    def codes(self):
        """Return the underlying integer codes as an Int32 Series."""
        from .series import Series
        col_codes = _openkl.cat_get_codes(self._s._col)
        return Series(col_codes, name=f"{self._s.name}_codes", device=self._s.device)

    @property
    def ordered(self) -> bool:
        """Whether the categorical is ordered."""
        return bool(self._s._col.is_ordered)

    def reorder_categories(self, new_categories: Sequence[str], ordered: Optional[bool] = None):
        """
        Reorder categories and remap existing integer codes.
        """
        from .series import Series
        ord_flag = self.ordered if ordered is None else bool(ordered)
        new_col = _openkl.cat_reorder_categories(self._s._col, [str(c) for c in new_categories], ord_flag)
        return Series(new_col, name=self._s.name, device=self._s.device)

    def add_categories(self, new_categories: Sequence[str]):
        """
        Append new categories to the existing category dictionary.
        """
        from .series import Series
        new_col = _openkl.cat_add_categories(self._s._col, [str(c) for c in new_categories])
        return Series(new_col, name=self._s.name, device=self._s.device)

    def remove_categories(self, removals: Sequence[str]):
        """
        Remove categories from the dictionary; values with removed categories become -1.
        """
        from .series import Series
        new_col = _openkl.cat_remove_categories(self._s._col, [str(c) for c in removals])
        return Series(new_col, name=self._s.name, device=self._s.device)

    def set_categories(self, new_categories: Sequence[str], ordered: Optional[bool] = None):
        """
        Set new categories, mapping matching existing categories and setting non-matching to -1.
        """
        from .series import Series
        ord_flag = self.ordered if ordered is None else bool(ordered)
        new_col = _openkl.cat_set_categories(self._s._col, [str(c) for c in new_categories], ord_flag)
        return Series(new_col, name=self._s.name, device=self._s.device)

    def as_ordered(self):
        """Set the categorical as ordered."""
        return self.reorder_categories(self.categories, ordered=True)

    def as_unordered(self):
        """Set the categorical as unordered."""
        return self.reorder_categories(self.categories, ordered=False)


def Categorical(values, categories=None, ordered=False, dtype=None, name=None, device="auto"):
    """
    Construct a Categorical OpenKL Series.

    Parameters:
    -----------
    values: list, numpy array, or Series
        The raw string values to encode.
    categories: sequence of str, optional
        Explicit category dictionary in desired order.
    ordered: bool, default False
        Whether the categories are ordered.
    name: str, optional
        Name of the Series.
    """
    from .series import Series, _parse_device

    dev = _parse_device(device)
    if isinstance(dtype, CategoricalDtype):
        if categories is None:
            categories = dtype.categories
        ordered = dtype.ordered

    str_list = [str(x) for x in values]
    fixed_cats = [str(c) for c in categories] if categories is not None else []
    cat_col = _openkl.make_categorical(str_list, fixed_cats, bool(ordered), dev, str(name or ""))
    return Series(cat_col, name=name, device=device)
