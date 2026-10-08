#!/usr/bin/env python3
"""
Example 06: Out-of-Core Spillable GroupBy under Strict RAM Budgets.
Demonstrates bounded-memory SwissTable aggregation that partitions large cardinalities
into 256-way radix partitions and automatically spills overflow partitions to NVMe disk.
"""

import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import numpy as np
import openkl as okl


def main():
    print("=== Example 06: Out-of-Core Spillable GroupBy Aggregation ===")
    n_rows = 200_000
    n_keys = 20_000
    rng = np.random.default_rng(42)

    # Generate dataset with high cardinality keys
    keys = rng.integers(0, n_keys, size=n_rows, dtype=np.int64)
    values = rng.uniform(1.0, 100.0, size=n_rows).astype(np.float64)

    df = okl.DataFrame({
        "customer_id": keys,
        "spend": values,
    })

    print(f"Generated {len(df):,} rows with {n_keys:,} unique customer IDs.")

    # Execute out-of-core spillable groupby with a deliberately tiny memory budget
    # (force NVMe spill by limiting in-memory keys to 2,000)
    with tempfile.TemporaryDirectory() as tmp_dir:
        print(f"Executing spillable aggregation with max_in_memory_keys=2000 (Spill Dir: {tmp_dir})...")
        agg_result = df.groupby_spill(
            by="customer_id",
            agg={"spend": "sum"},
            max_in_memory_keys=2000,
            num_radix_bits=8,
            spill_dir=tmp_dir,
            cleanup_temp=True,
        )

        print(f"Aggregation complete. Result contains {len(agg_result):,} aggregated customer rows.")
        print("\nSample Aggregated Results:")
        print(agg_result.head(5))

    print("\nFinished successfully.")


if __name__ == "__main__":
    main()
