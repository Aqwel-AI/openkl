#!/usr/bin/env python3
"""
Example 02: Geospatial Fleet Logistics & Spatial Join Matching.
Demonstrates sub-millisecond Haversine geodesic distance, spatial grid partitioning,
and spatial joins between delivery couriers and customer orders.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import numpy as np
import openkl as okl
from openkl.geo import spatial_join, haversine_np


def main():
    print("=== Example 02: Geospatial Logistics & Spatial Join ===")
    rng = np.random.default_rng(101)

    # 1. Couriers in Manhattan, NYC
    n_couriers = 500
    courier_lats = rng.uniform(40.70, 40.80, size=n_couriers)
    courier_lons = rng.uniform(-74.02, -73.93, size=n_couriers)
    courier_ids = [f"COURIER_{i:04d}" for i in range(n_couriers)]

    df_couriers = okl.DataFrame({
        "courier_id": courier_ids,
        "lat": courier_lats,
        "lon": courier_lons,
    })

    # 2. Customer Delivery Orders
    n_orders = 2_000
    order_lats = rng.uniform(40.71, 40.79, size=n_orders)
    order_lons = rng.uniform(-74.01, -73.94, size=n_orders)
    order_ids = [f"ORD_{i:05d}" for i in range(n_orders)]

    df_orders = okl.DataFrame({
        "order_id": order_ids,
        "lat": order_lats,
        "lon": order_lons,
    })

    print(f"Generated {len(df_couriers)} couriers and {len(df_orders)} pending customer orders.")

    # 3. Spatial Grid Join within 0.8 km radius
    print("Performing high-speed spatial join (max_distance_km = 0.8 km)...")
    matches = spatial_join(
        df_orders,
        df_couriers,
        left_on=("lat", "lon"),
        right_on=("lat", "lon"),
        max_distance_km=0.8,
    )

    print(f"Dispatched {len(matches):,} proximity matches within 800 meters.")
    if len(matches) > 0:
        print("\nSample Spatial Matches:")
        print(matches.head(5))

    print("\nFinished successfully.")


if __name__ == "__main__":
    main()
