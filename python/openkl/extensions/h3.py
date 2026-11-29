"""
OpenKL Vectorized Geospatial H3 / S2 Hierarchical Hexagonal Indexing (openkl.h3).

Provides Uber H3 discrete global grid hexagonal indexing and Google S2 spherical
geometry embedded directly in columnar memory for ultra-fast spatial grouping and aggregation.
"""

from typing import List, Tuple, Union, Optional
from .. import _openkl

# Re-export core functions and classes
geo_to_h3 = _openkl.geo_to_h3
h3_to_geo = _openkl.h3_to_geo
is_valid_h3 = _openkl.is_valid_h3
get_resolution = _openkl.get_resolution
get_base_cell = _openkl.get_base_cell
h3_to_string = _openkl.h3_to_string
string_to_h3 = _openkl.string_to_h3
h3_to_parent = _openkl.h3_to_parent
h3_to_children = _openkl.h3_to_children
k_ring = _openkl.k_ring
h3_distance = _openkl.h3_distance

geo_to_s2 = _openkl.geo_to_s2
s2_to_geo = _openkl.s2_to_geo
s2_parent = _openkl.s2_parent

H3ColumnOps = _openkl.H3ColumnOps


def geo_to_h3_series(lat_series, lon_series, resolution: int = 8):
    """Vectorized conversion of latitude and longitude Series into an H3 index Series."""
    from ..core.series import Series
    col = H3ColumnOps.geo_to_h3(lat_series._col, lon_series._col, resolution)
    return Series(col, name="h3_index")


def h3_to_parent_series(h3_series, parent_resolution: int):
    """Vectorized conversion of an H3 index Series to parent cells at parent_resolution."""
    from ..core.series import Series
    col = H3ColumnOps.h3_to_parent(h3_series._col, parent_resolution)
    return Series(col, name=f"{h3_series.name}_parent")


class H3Accessor:
    """DataFrame and Series accessor for H3 / S2 hierarchical hexagonal indexing."""

    def __init__(self, obj):
        self._obj = obj

    # --- Series operations ---
    def to_parent(self, parent_res: int):
        """Convert a Series of H3 cell indices to their parent cells at a coarser resolution."""
        from ..core.series import Series
        col = H3ColumnOps.h3_to_parent(self._obj._col, parent_res)
        return Series(col, name=f"{self._obj.name}_parent")

    def to_string(self) -> List[str]:
        """Convert a Series of H3 64-bit integers to standard hexadecimal strings."""
        return [h3_to_string(int(x)) for x in self._obj.to_list()]

    def to_geo(self) -> List[Tuple[float, float]]:
        """Convert a Series of H3 indices to their geographic coordinates (lat, lon)."""
        return [h3_to_geo(int(x)) for x in self._obj.to_list()]

    # --- DataFrame operations ---
    def add_cell_index(
        self,
        lat_col: str,
        lon_col: str,
        resolution: int = 8,
        out_col: str = "h3_index",
    ):
        """
        Compute H3 cell indices from latitude and longitude columns and add as a new column.
        """
        from ..core.series import Series
        c_lat = self._obj[lat_col]._col
        c_lon = self._obj[lon_col]._col
        h3_col = H3ColumnOps.geo_to_h3(c_lat, c_lon, resolution)
        df_copy = self._obj.copy()
        df_copy[out_col] = Series(h3_col, name=out_col)
        return df_copy

    def aggregate(
        self,
        lat_col: str,
        lon_col: str,
        resolution: int = 8,
        agg_col: str = "",
        agg_op: str = "count",
    ):
        """
        Perform spatial binning and aggregation grouping by H3 cell index.
        """
        from ..core.dataframe import DataFrame
        tbl = H3ColumnOps.spatial_bin_aggregate(
            self._obj._tbl, lat_col, lon_col, resolution, agg_col, agg_op
        )
        return DataFrame(tbl)
