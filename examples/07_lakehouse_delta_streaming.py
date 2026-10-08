#!/usr/bin/env python3
"""
Example 07: Federated Cross-Lakehouse & Live Streaming Engine.
Demonstrates uniting real-time streaming trade events with historical Delta Lake
dimension tables into a single SQL query without running heavyweight Trino clusters.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import openkl as okl
from openkl.federated import FederatedEngine


def main():
    print("=== Example 07: Federated Lakehouse & Streaming Engine ===")

    # 1. Historical Customer Master Table (simulating Lakehouse / Delta Lake dimension table)
    df_customers = okl.DataFrame({
        "customer_id": [101, 102, 103, 104],
        "tier": ["Gold", "Platinum", "Silver", "Platinum"],
        "region": ["US-East", "EU-West", "APAC", "US-West"],
    })

    # 2. Live Ingested Streaming Trades (simulating streaming micro-batch from Kafka)
    df_stream = okl.DataFrame({
        "trade_id": ["T-9001", "T-9002", "T-9003", "T-9004", "T-9005"],
        "customer_id": [101, 102, 101, 104, 103],
        "symbol": ["AAPL", "NVDA", "AAPL", "MSFT", "GOOGL"],
        "notional": [45000.0, 120000.0, 32000.0, 85000.0, 15000.0],
    })

    # 3. Register with FederatedEngine
    engine = FederatedEngine()
    engine.register_table("historical_customers", df_customers)
    engine.register_stream("live_stream", df_stream)

    print(f"Registered sources in Federated Catalog: {engine.list_sources()}")

    # 4. Cross-Source Federated SQL Join
    federated_query = """
        SELECT c.tier,
               c.region,
               count(*) AS trade_count,
               sum(s.notional) AS total_notional
        FROM live_stream s
        JOIN historical_customers c ON s.customer_id = c.customer_id
        GROUP BY c.tier, c.region
        ORDER BY total_notional DESC
    """

    print("Executing federated query joining live streaming ticks with historical dimension attributes...")
    res = engine.sql(federated_query)

    print("\nFederated Query Results:")
    print(res)

    print("\nFinished successfully.")


if __name__ == "__main__":
    main()
