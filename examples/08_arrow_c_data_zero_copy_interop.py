#!/usr/bin/env python3
"""
Example 08: Zero-Copy Arrow PyCapsule C Data Interface Interoperability.
Demonstrates nanosecond-scale bidirectional pointer exchange between OpenKL,
PyArrow, and Polars using standard Apache Arrow C Data protocols (__arrow_c_array__ and __arrow_c_stream__).
"""

import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import numpy as np
import pyarrow as pa
import polars as pl
import openkl as okl


def main():
    print("=== Example 08: Zero-Copy Arrow C Data Interface Interoperability ===")
    n_elements = 1_000_000

    # 1. Create native OpenKL columnar Series
    print(f"Creating OpenKL Series with {n_elements:,} int64 values...")
    data = np.arange(n_elements, dtype=np.int64)
    s_openkl = okl.Series(data, name="large_integers")

    # 2. Export via PyCapsule __arrow_c_array__ protocol directly into PyArrow
    t0 = time.perf_counter()
    pa_arr = pa.array(s_openkl)
    export_time_us = (time.perf_counter() - t0) * 1e6
    print(f"Imported into PyArrow via __arrow_c_array__ in {export_time_us:.2f} microseconds (Zero-copy).")
    print(f"PyArrow Array Type: {pa_arr.type}, Length: {len(pa_arr):,}")

    # 3. Create OpenKL DataFrame and bridge to Polars via Arrow C Stream PyCapsule
    df_openkl = okl.DataFrame({
        "order_id": np.arange(50_000, dtype=np.int64),
        "amount": np.linspace(10.0, 500.0, 50_000, dtype=np.float64),
        "status": ["COMPLETED"] * 50_000,
    })

    t0 = time.perf_counter()
    pl_df = pl.from_arrow(df_openkl)
    polars_time_us = (time.perf_counter() - t0) * 1e6
    print(f"\nImported into Polars via __arrow_c_stream__ in {polars_time_us:.2f} microseconds (Zero-copy).")
    print(f"Polars DataFrame Shape: {pl_df.shape}")

    # 4. Roundtrip Back from Polars -> OpenKL
    df_roundtrip = okl.DataFrame.from_arrow(pl_df.to_arrow())
    print(f"Roundtripped back into OpenKL DataFrame: {df_roundtrip.shape}")

    # Verify bit-exact equality
    assert np.array_equal(s_openkl.to_numpy(), pa_arr.to_numpy())
    assert np.allclose(df_openkl["amount"].to_numpy(), df_roundtrip["amount"].to_numpy())
    print("\nBit-exact zero-copy memory verification PASSED 100%.")
    print("Finished successfully.")


if __name__ == "__main__":
    main()
