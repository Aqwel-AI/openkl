"""
Tests for Phase 41: Vectorized Geospatial H3 / S2 Hierarchical Hexagonal Indexing (openkl.h3).
"""

import math
import pytest
import openkl as okl
from openkl.h3 import (
    geo_to_h3,
    h3_to_geo,
    is_valid_h3,
    get_resolution,
    get_base_cell,
    h3_to_string,
    string_to_h3,
    h3_to_parent,
    h3_to_children,
    k_ring,
    h3_distance,
    geo_to_s2,
    s2_to_geo,
    s2_parent,
    geo_to_h3_series,
    h3_to_parent_series,
)


def test_h3_basic_conversion():
    lat = 37.7749
    lon = -122.4194
    res = 8

    # Convert coordinates to H3
    h3_idx = geo_to_h3(lat, lon, res)
    assert h3_idx != 0
    assert is_valid_h3(h3_idx)
    assert get_resolution(h3_idx) == res

    # Convert back to coordinates
    lat_out, lon_out = h3_to_geo(h3_idx)
    assert math.isclose(lat, lat_out, abs_tol=0.05)
    assert math.isclose(lon, lon_out, abs_tol=0.05)

    # String format
    h3_str = h3_to_string(h3_idx)
    assert isinstance(h3_str, str)
    assert len(h3_str) == 16
    parsed = string_to_h3(h3_str)
    assert parsed == h3_idx


def test_h3_hierarchy_parent_children():
    lat = 40.7128
    lon = -74.0060
    res = 7

    h3_idx = geo_to_h3(lat, lon, res)
    assert get_resolution(h3_idx) == 7

    # Parent resolution 6
    parent_idx = h3_to_parent(h3_idx, 6)
    assert get_resolution(parent_idx) == 6
    assert is_valid_h3(parent_idx)

    # Grandparent resolution 5
    gparent_idx = h3_to_parent(h3_idx, 5)
    assert get_resolution(gparent_idx) == 5

    # Children resolution 8
    children = h3_to_children(h3_idx, 8)
    assert len(children) == 7
    for child in children:
        assert get_resolution(child) == 8
        assert h3_to_parent(child, 7) == h3_idx


def test_h3_k_ring_and_distance():
    lat = 37.7749
    lon = -122.4194
    res = 8

    origin = geo_to_h3(lat, lon, res)

    # k_ring 0
    ring0 = k_ring(origin, 0)
    assert len(ring0) == 1
    assert ring0[0] == origin

    # k_ring 1 (origin + 6 neighbors = 7 cells)
    ring1 = k_ring(origin, 1)
    assert len(ring1) == 7
    assert origin in ring1

    # k_ring 2 (1 + 6 + 12 = 19 cells)
    ring2 = k_ring(origin, 2)
    assert len(ring2) >= 19
    for c in ring1:
        assert c in ring2

    # Distance
    assert h3_distance(origin, origin) == 0
    for neighbor in ring1:
        if neighbor != origin:
            assert h3_distance(origin, neighbor) == 1


def test_s2_geometry():
    lat = 48.8566
    lon = 2.3522
    level = 12

    s2_id = geo_to_s2(lat, lon, level)
    assert s2_id != 0

    lat_out, lon_out = s2_to_geo(s2_id)
    assert math.isclose(lat, lat_out, abs_tol=0.05)
    assert math.isclose(lon, lon_out, abs_tol=0.05)

    parent_level = 10
    parent_s2 = s2_parent(s2_id, parent_level)
    assert parent_s2 != s2_id


def test_vectorized_series_ops():
    lats = [37.7749, 40.7128, 51.5074, 35.6762]
    lons = [-122.4194, -74.0060, -0.1278, 139.6503]

    s_lat = okl.Series(lats)
    s_lon = okl.Series(lons)

    h3_series = geo_to_h3_series(s_lat, s_lon, resolution=8)
    assert len(h3_series) == 4

    for i in range(len(h3_series)):
        idx = h3_series[i]
        assert is_valid_h3(idx)
        assert get_resolution(idx) == 8

    # Parent series
    parent_series = h3_to_parent_series(h3_series, parent_resolution=6)
    assert len(parent_series) == 4
    for i in range(len(parent_series)):
        pidx = parent_series[i]
        assert get_resolution(pidx) == 6


def test_series_h3_accessor():
    lats = [37.7749, 37.7752]
    lons = [-122.4194, -122.4180]

    s_lat = okl.Series(lats)
    s_lon = okl.Series(lons)
    h3_series = geo_to_h3_series(s_lat, s_lon, resolution=9)

    # .h3.to_parent
    p_series = h3_series.h3.to_parent(7)
    assert len(p_series) == 2
    for p in p_series:
        assert get_resolution(p) == 7

    # .h3.to_string
    str_series = h3_series.h3.to_string()
    assert len(str_series) == 2
    for s in str_series:
        assert isinstance(s, str)
        assert len(s) == 16


def test_dataframe_h3_accessor_and_aggregation():
    data = {
        "lat": [37.7749, 37.7750, 40.7128, 40.7129, 51.5074],
        "lon": [-122.4194, -122.4195, -74.0060, -74.0061, -0.1278],
        "speed": [25.5, 30.2, 15.0, 18.4, 45.0],
        "fare": [12.0, 15.5, 8.0, 9.5, 22.0],
    }
    df = okl.DataFrame(data)

    # Add H3 cell column
    df_h3 = df.h3.add_cell_index(lat_col="lat", lon_col="lon", resolution=8, out_col="h3_res8")
    assert "h3_res8" in df_h3.columns
    assert len(df_h3) == 5

    # Aggregate by H3 bin
    agg_df = df_h3.h3.aggregate(
        lat_col="lat",
        lon_col="lon",
        resolution=8,
        agg_col="speed",
        agg_op="mean",
    )
    assert "h3_index" in agg_df.columns
    assert "speed_mean" in agg_df.columns
    assert len(agg_df) >= 3  # SF cluster, NYC cluster, London cluster
