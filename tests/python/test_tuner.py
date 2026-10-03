"""
Tests for Phase 43: Autonomous Workload Auto-Tuner & Self-Driving Secondary Indices (openkl.tuner).
"""

import pytest
import openkl as okl
from openkl.tuner import (
    IndexType,
    index_type_to_string,
    string_to_index_type,
    ColumnAccessStats,
    IndexRecommendation,
    QueryTelemetryCollector,
    BaseSecondaryIndex,
    ZonemapIndex,
    BitmapIndex,
    BTreeIndex,
    WorkloadAutoTuner,
    SelfDrivingTable,
    global_telemetry,
)


def test_query_telemetry_collection():
    collector = global_telemetry()
    collector.reset()

    collector.record_filter("accounts", "balance", ">", 0.15, 0.45)
    collector.record_filter("accounts", "balance", "<", 0.05, 0.35)
    collector.record_scan("accounts", "balance", 5000, 1.2)
    collector.record_sort("accounts", "balance", 2.0)
    collector.record_join("accounts", "balance", "transactions", "acc_id")

    stats = collector.get_stats("accounts", "balance")
    assert stats.table_name == "accounts"
    assert stats.column_name == "balance"
    assert stats.filter_count == 2
    assert stats.scan_count == 1
    assert stats.sort_count == 1
    assert stats.join_count == 1
    assert stats.average_selectivity() == pytest.approx(0.10, abs=1e-3)


def test_zonemap_indexing():
    n = 3000
    df = okl.DataFrame({"val": [i for i in range(n)]})

    df.tuner.create_index("val", "zonemap")
    assert df.tuner.has_index("val")
    assert "val" in df.tuner.indexed_columns()

    filtered = df.tuner.indexed_filter("val", ">", 2500)
    assert isinstance(filtered, okl.DataFrame)
    assert len(filtered) == 499


def test_bitmap_indexing():
    n = 2000
    df = okl.DataFrame({
        "cat": [i % 4 for i in range(n)],
        "val": [10.0 + i for i in range(n)],
    })

    df.tuner.create_index("cat", "bitmap")
    assert df.tuner.has_index("cat")

    filtered = df.tuner.indexed_filter("cat", "==", 2)
    assert len(filtered) == 500


def test_btree_indexing():
    n = 2000
    raw_ids = [(i * 37) % 5000 for i in range(n)]
    df = okl.DataFrame({"user_id": raw_ids})

    df.tuner.create_index("user_id", "btree")
    assert df.tuner.has_index("user_id")

    filtered = df.tuner.indexed_filter("user_id", "<", 100)
    expected_count = sum(1 for x in raw_ids if x < 100)
    assert len(filtered) == expected_count


def test_workload_auto_tuner_and_recommendations():
    n = 2000
    df = okl.DataFrame({
        "order_id": [i for i in range(n)],
        "status": [i % 3 for i in range(n)],
        "amount": [100.0 + (i % 50) for i in range(n)],
    })

    df.tuner.record_filter("order_id", ">", 0.05, 0.4)
    df.tuner.record_filter("status", "==", 0.33, 0.2)

    recs = df.tuner.recommend_indices(min_utility=0.01)
    assert len(recs) > 0

    sort_key = df.tuner.recommend_sort_key()
    assert sort_key in df.columns

    built = df.tuner.auto_tune(min_utility=0.01)
    assert built > 0
    assert len(df.tuner.indexed_columns()) > 0


def test_top_level_exports():
    assert hasattr(okl, "IndexType")
    assert hasattr(okl, "WorkloadAutoTuner")
    assert hasattr(okl, "SelfDrivingTable")
    assert hasattr(okl, "global_telemetry")

    assert okl.index_type_to_string(okl.IndexType.Zonemap) == "Zonemap"
    assert okl.string_to_index_type("bitmap") == okl.IndexType.Bitmap
