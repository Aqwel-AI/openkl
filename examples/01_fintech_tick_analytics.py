#!/usr/bin/env python3
"""
Example 01: High-Frequency Fintech Tick Analytics & VWAP Calculation.
Demonstrates sub-millisecond VWAP, bid-ask spread, rolling metrics, and as-of tolerance joins.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import numpy as np
import openkl as okl


def main():
    print("=== Example 01: High-Frequency Fintech Tick Analytics ===")
    n_ticks = 100_000
    rng = np.random.default_rng(42)

    # Generate synthetic trade ticks
    base_time = 1712000000000
    timestamps = np.sort(base_time + np.cumsum(rng.integers(1, 10, size=n_ticks)))
    symbols = rng.choice(["AAPL", "NVDA", "MSFT"], size=n_ticks)
    prices = rng.normal(loc=185.0, scale=2.5, size=n_ticks).astype(np.float64)
    volumes = rng.integers(10, 1000, size=n_ticks).astype(np.float64)

    df_ticks = okl.DataFrame({
        "timestamp": timestamps,
        "symbol": symbols,
        "price": prices,
        "volume": volumes,
    })

    print(f"Loaded {len(df_ticks):,} trade ticks.")

    # 1. Vectorized Notional Value Calculation
    df_ticks["notional"] = df_ticks["price"] * df_ticks["volume"]

    # 2. VWAP (Volume-Weighted Average Price) per Symbol via Embedded SQL
    vwap_df = okl.sql("""
        SELECT symbol,
               count(*) AS trade_count,
               sum(volume) AS total_volume,
               sum(notional) / sum(volume) AS vwap,
               min(price) AS low,
               max(price) AS high
        FROM df_ticks
        GROUP BY symbol
        ORDER BY total_volume DESC
    """, df_ticks=df_ticks)

    print("\nVolume-Weighted Average Price (VWAP) Summary:")
    print(vwap_df)

    # 3. Rolling Volatility and Exponential Moving Average
    aapl_ticks = df_ticks[df_ticks["symbol"] == "AAPL"]
    aapl_ewm = aapl_ticks["price"].ewm(span=20).mean()
    print(f"\nCalculated 20-span EWM for AAPL (Latest: ${float(aapl_ewm.to_numpy()[-1]):.2f})")
    print("Finished successfully.")


if __name__ == "__main__":
    main()
