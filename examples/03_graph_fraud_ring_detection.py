#!/usr/bin/env python3
"""
Example 03: Financial Fraud Ring & Anti-Money Laundering (AML) Graph Analytics.
Demonstrates columnar CSR graph construction directly from edge tables,
sub-millisecond PageRank, and connected components for detecting circular money loops.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import openkl as okl
from openkl.graph import Graph


def main():
    print("=== Example 03: Graph Fraud Ring & AML Detection ===")

    # Tabular transaction ledger: source_account -> dest_account with transferred amount
    # Notice the circular fraud ring between ACC_A -> ACC_B -> ACC_C -> ACC_A
    transactions = [
        # Normal transactions
        ("ACC_USER_1", "ACC_MERCHANT_1", 120.0),
        ("ACC_USER_2", "ACC_MERCHANT_1", 45.0),
        ("ACC_USER_3", "ACC_MERCHANT_2", 89.0),
        ("ACC_MERCHANT_1", "ACC_BANK", 165.0),
        # Circular fraud ring 1 (smurfing / structuring loop)
        ("ACC_MULE_1", "ACC_MULE_2", 9950.0),
        ("ACC_MULE_2", "ACC_MULE_3", 9920.0),
        ("ACC_MULE_3", "ACC_MULE_1", 9900.0),
        # Fraud ring 2
        ("ACC_RING2_A", "ACC_RING2_B", 5000.0),
        ("ACC_RING2_B", "ACC_RING2_C", 4950.0),
        ("ACC_RING2_C", "ACC_RING2_A", 4900.0),
    ]

    df_tx = okl.DataFrame({
        "src": [t[0] for t in transactions],
        "dst": [t[1] for t in transactions],
        "amount": [t[2] for t in transactions],
    })

    print(f"Loaded {len(df_tx)} financial transfer records.")

    # 1. Build Columnar CSR Graph directly from DataFrame
    graph = Graph(df_tx, src="src", dst="dst", weight="amount", directed=True)
    print(f"Constructed CSR Graph: {graph.num_nodes} nodes, {graph.num_edges} edges.")

    # 2. Run PageRank to detect high-centrality clearing hubs
    pr_df = graph.pagerank(damping=0.85, max_iter=30)
    print("\nPageRank Centrality Scores:")
    print(pr_df)

    # 3. Weakly Connected Components to isolate independent fraud syndicates
    components_df = graph.connected_components()
    print("\nIsolated Graph Components (Fraud Clusters):")
    print(components_df)

    print("\nFinished successfully.")


if __name__ == "__main__":
    main()
