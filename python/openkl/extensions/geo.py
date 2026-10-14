"""
High-Performance GeoSpatial & GIS Columnar Engine (Phase 23).

Provides:
- Columnar geometry representations (Point, BoundingBox, Geohash)
- Vectorized Geodesic distance (Haversine great-circle distance)
- Point-In-Polygon (PIP) ray-casting containment
- Spatial Grid Indexing & High-Throughput Spatial Joins
- GeoPandas-compatible .geo accessor and points_from_xy
"""

import math
from typing import List, Tuple, Dict, Any, Optional, Union
import numpy as np

from ..core.dataframe import DataFrame
from ..core.series import Series

EARTH_RADIUS_KM = 6371.0088


def deg_to_rad(deg):
    return deg * (np.pi / 180.0)


def haversine_np(lat1, lon1, lat2, lon2):
    """Vectorized Haversine distance in kilometers over NumPy arrays or floats."""
    dlat = deg_to_rad(lat2 - lat1)
    dlon = deg_to_rad(lon2 - lon1)
    rlat1 = deg_to_rad(lat1)
    rlat2 = deg_to_rad(lat2)

    a = (np.sin(dlat * 0.5) ** 2) + np.cos(rlat1) * np.cos(rlat2) * (np.sin(dlon * 0.5) ** 2)
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(np.maximum(0.0, 1.0 - a)))
    return EARTH_RADIUS_KM * c


def point_in_polygon_raycast(lat: float, lon: float, polygon: List[Tuple[float, float]]) -> bool:
    """Ray casting algorithm for point-in-polygon containment test."""
    if len(polygon) < 3:
        return False
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        yi, xi = polygon[i] # lat, lon
        yj, xj = polygon[j]
        intersect = ((yi > lat) != (yj > lat)) and (lon < (xj - xi) * (lat - yi) / (yj - yi) + xi)
        if intersect:
            inside = not inside
        j = i
    return inside


BASE32_ALPHABET = "0123456789bcdefghjkmnpqrstuvwxyz"


def geohash_encode_single(lat: float, lon: float, precision: int = 7) -> str:
    """Encode latitude and longitude into a geohash string."""
    min_lat, max_lat = -90.0, 90.0
    min_lon, max_lon = -180.0, 180.0
    geohash = []
    bits = 0
    ch = 0
    is_even = True

    while len(geohash) < precision:
        if is_even:
            mid = (min_lon + max_lon) / 2.0
            if lon >= mid:
                ch |= (1 << (4 - bits))
                min_lon = mid
            else:
                max_lon = mid
        else:
            mid = (min_lat + max_lat) / 2.0
            if lat >= mid:
                ch |= (1 << (4 - bits))
                min_lat = mid
            else:
                max_lat = mid
        is_even = not is_even
        bits += 1

        if bits == 5:
            geohash.append(BASE32_ALPHABET[ch])
            bits = 0
            ch = 0

    return "".join(geohash)


class GeoAccessor:
    """
    Vectorized GeoSpatial accessor for OpenKL DataFrames and Series.
    Accessed via df.geo or s.geo.
    """

    def __init__(self, obj: Union[DataFrame, Series], lat_col: Optional[str] = None, lon_col: Optional[str] = None):
        self._obj = obj
        self._lat_col = lat_col
        self._lon_col = lon_col

    def _resolve_cols(self) -> Tuple[str, str]:
        if self._lat_col and self._lon_col:
            return self._lat_col, self._lon_col
        if isinstance(self._obj, DataFrame):
            cols = [c.lower() for c in self._obj.columns]
            name_map = {c.lower(): c for c in self._obj.columns}
            for lat_cand, lon_cand in [
                ("lat", "lon"),
                ("latitude", "longitude"),
                ("pickup_latitude", "pickup_longitude"),
                ("y", "x")
            ]:
                if lat_cand in cols and lon_cand in cols:
                    return name_map[lat_cand], name_map[lon_cand]
            raise ValueError("Could not automatically detect latitude and longitude columns. Please specify lat_col and lon_col.")
        raise TypeError("GeoAccessor requires DataFrame with coordinate columns or explicit lat_col and lon_col.")

    def haversine_distance(
        self,
        lat2: Union[float, Series, np.ndarray],
        lon2: Union[float, Series, np.ndarray]
    ) -> Series:
        """
        Compute vectorized Haversine great-circle distance in kilometers.
        Can calculate distance to a scalar origin or row-wise between coordinates.
        """
        lat_c, lon_c = self._resolve_cols()
        lat1 = self._obj[lat_c].to_numpy()
        lon1 = self._obj[lon_c].to_numpy()

        if isinstance(lat2, Series):
            lat2 = lat2.to_numpy()
        if isinstance(lon2, Series):
            lon2 = lon2.to_numpy()

        dists = haversine_np(lat1, lon1, lat2, lon2)
        return Series(dists, name="distance_km")

    def within_radius(self, center_lat: float, center_lon: float, radius_km: float) -> Series:
        """
        Return a boolean Series mask of rows whose coordinates are within radius_km
        of the specified origin point.
        """
        dists = self.haversine_distance(center_lat, center_lon)
        mask = dists.to_numpy() <= radius_km
        return Series(mask, name="within_radius")

    def point_in_polygon(self, polygon: List[Tuple[float, float]]) -> Series:
        """
        Evaluate ray-casting Point-in-Polygon (PIP) containment for each row.
        polygon: list of (lat, lon) vertices.
        """
        lat_c, lon_c = self._resolve_cols()
        lats = self._obj[lat_c].to_numpy()
        lons = self._obj[lon_c].to_numpy()

        inside_mask = np.zeros(len(lats), dtype=bool)
        for i in range(len(lats)):
            inside_mask[i] = point_in_polygon_raycast(float(lats[i]), float(lons[i]), polygon)

        return Series(inside_mask, name="in_polygon")

    def geohash(self, precision: int = 7) -> Series:
        """Vectorized Geohash encoding of coordinates."""
        lat_c, lon_c = self._resolve_cols()
        lats = self._obj[lat_c].to_numpy()
        lons = self._obj[lon_c].to_numpy()

        hashes = [geohash_encode_single(float(lats[i]), float(lons[i]), precision) for i in range(len(lats))]
        return Series(hashes, name="geohash")

    def bounding_box(self) -> Dict[str, float]:
        """Compute the spatial axis-aligned bounding box (AABB)."""
        lat_c, lon_c = self._resolve_cols()
        lats = self._obj[lat_c].to_numpy()
        lons = self._obj[lon_c].to_numpy()
        return {
            "min_lat": float(np.min(lats)),
            "max_lat": float(np.max(lats)),
            "min_lon": float(np.min(lons)),
            "max_lon": float(np.max(lons)),
        }


def points_from_xy(x: Any, y: Any, crs: str = "EPSG:4326") -> DataFrame:
    """
    Construct an OpenKL DataFrame from coordinate arrays (GeoPandas-compatible helper).
    x: longitude array
    y: latitude array
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if len(x_arr) != len(y_arr):
        raise ValueError("Coordinate lengths for x (longitude) and y (latitude) must match")

    return DataFrame({
        "lon": x_arr,
        "lat": y_arr
    })


def spatial_join(
    left_df: DataFrame,
    right_df: DataFrame,
    left_on: Tuple[str, str] = ("lat", "lon"),
    right_on: Tuple[str, str] = ("lat", "lon"),
    max_distance_km: float = 1.0,
    how: str = "inner"
) -> DataFrame:
    """
    High-Performance Spatial Join joining two DataFrames where geodesic distance <= max_distance_km.
    Uses spatial grid hashing for sub-linear matching.
    """
    l_lat_col, l_lon_col = left_on
    r_lat_col, r_lon_col = right_on

    l_lats = left_df[l_lat_col].to_numpy()
    l_lons = left_df[l_lon_col].to_numpy()
    r_lats = right_df[r_lat_col].to_numpy()
    r_lons = right_df[r_lon_col].to_numpy()

    # Build spatial grid over right table
    # cell size in degrees: roughly 1 deg lat ~ 111 km
    cell_size = max(0.01, max_distance_km / 111.0)
    grid: Dict[Tuple[int, int], List[int]] = {}

    for j in range(len(r_lats)):
        c_lat = int(math.floor(r_lats[j] / cell_size))
        c_lon = int(math.floor(r_lons[j] / cell_size))
        grid.setdefault((c_lat, c_lon), []).append(j)

    matched_left = []
    matched_right = []
    distances = []

    for i in range(len(l_lats)):
        lat1 = float(l_lats[i])
        lon1 = float(l_lons[i])

        c_lat = int(math.floor(lat1 / cell_size))
        c_lon = int(math.floor(lon1 / cell_size))

        # Check 3x3 surrounding cells
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                candidates = grid.get((c_lat + dy, c_lon + dx))
                if candidates:
                    for j in candidates:
                        lat2 = float(r_lats[j])
                        lon2 = float(r_lons[j])
                        d = haversine_np(lat1, lon1, lat2, lon2)
                        if d <= max_distance_km:
                            matched_left.append(i)
                            matched_right.append(j)
                            distances.append(d)

    if not matched_left:
        # Return empty dataframe with merged schema
        res_cols = {}
        for c in left_df.columns:
            name = f"{c}_left" if c in right_df.columns else c
            res_cols[name] = []
        for c in right_df.columns:
            name = f"{c}_right" if c in left_df.columns else c
            res_cols[name] = []
        res_cols["distance_km"] = []
        return DataFrame(res_cols)

    # Slice matched rows
    left_sub = left_df.iloc[matched_left]
    right_sub = right_df.iloc[matched_right]

    combined = {}
    for c in left_df.columns:
        name = f"{c}_left" if c in right_df.columns else c
        combined[name] = left_sub[c].to_numpy()
    for c in right_df.columns:
        name = f"{c}_right" if c in left_df.columns else c
        combined[name] = right_sub[c].to_numpy()
    combined["distance_km"] = np.array(distances, dtype=np.float64)

    return DataFrame(combined)
