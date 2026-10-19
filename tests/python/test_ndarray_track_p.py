"""
Test Suite for OpenKL Track P: Autonomous Native Query Optimizer & Adaptive Execution (Phases 281–285).

Validates:
- Phase 281: HyperLogLog64 & CountMinSketch64 Approximate Statistics
- Phase 282: Cost-Based Dynamic Programming Join Order Optimizer
- Phase 283: Adaptive Query Execution (AQE), Dynamic Join Conversion & Skew Partition Splitting
- Phase 284: Self-Tuning Bit-Sliced Secondary Indices & Incremental Materialized Views
- Phase 285: Multi-Query Subexpression Merging, Fingerprinting & Shared-Memory Scan Pipeline
"""

import pytest
import numpy as np
import openkl as okl
from openkl import Table, Column, DataType
import openkl.optimizer as opt


# ============================================================================
# Phase 281: HyperLogLog & Count-Min Sketch Approximate Statistics
# ============================================================================

def test_sketches_hyperloglog_and_count_min():
    # 1. HyperLogLog64
    hll = opt.HyperLogLog64(precision=12) # m = 4096 registers
    assert hll.num_registers == 4096
    assert hll.precision == 12
    assert hll.standard_error < 0.02

    # Ingest 15,000 distinct items
    n_distinct = 15000
    for i in range(n_distinct):
        hll.add_int64(i)

    est = hll.estimate_cardinality()
    rel_err = abs(est - n_distinct) / n_distinct
    assert rel_err < 0.05, f"HLL relative error {rel_err:.4f} must be < 5%"

    # Set operations (Union, Intersection, Jaccard)
    hll2 = opt.HyperLogLog64(precision=12)
    for i in range(10000, 25000):
        hll2.add_int64(i)

    hll_union = opt.HyperLogLog64.compute_union(hll, hll2)
    est_union = hll_union.estimate_cardinality()
    # True union is 0..25000 = 25000 items
    assert abs(est_union - 25000.0) / 25000.0 < 0.06

    est_inter = opt.HyperLogLog64.estimate_intersection(hll, hll2)
    # True intersection is 10000..15000 = 5000 items
    assert abs(est_inter - 5000.0) / 5000.0 < 0.15

    jaccard = opt.HyperLogLog64.estimate_jaccard(hll, hll2)
    # True Jaccard = 5000 / 25000 = 0.20
    assert 0.14 <= jaccard <= 0.28

    # 2. Count-Min Sketch
    cms = opt.CountMinSketch64(width=1024, depth=5, conservative=True)
    assert cms.width == 1024
    assert cms.depth == 5
    assert cms.is_conservative is True

    cms.update_string("heavy_key", count=250)
    cms.update_string("medium_key", count=50)
    for i in range(200):
        cms.update_string(f"noise_{i}", count=1)

    assert cms.estimate_string("heavy_key") >= 250
    assert cms.estimate_string("medium_key") >= 50
    assert cms.estimate_string("nonexistent") <= 2

    heavy = cms.get_heavy_hitters(threshold_ratio=0.10) # >= 10% of total
    assert len(heavy) >= 1
    assert heavy[0].key == "heavy_key"
    assert heavy[0].estimated_frequency >= 250


# ============================================================================
# Phase 282: Cost-Based Dynamic Programming Join Order Optimizer
# ============================================================================

def test_dp_join_order_optimizer():
    cfg = opt.CostModelConfig()
    cfg.broadcast_threshold_rows = 50000.0
    optimizer = opt.DPJoinOptimizer(cfg)

    # Tables
    t_lineitem = optimizer.add_table("lineitem", estimated_rows=6000000.0, row_width_bytes=120.0)
    t_orders = optimizer.add_table("orders", estimated_rows=1500000.0, row_width_bytes=80.0)
    t_customer = optimizer.add_table("customer", estimated_rows=150000.0, row_width_bytes=64.0)
    t_nation = optimizer.add_table("nation", estimated_rows=25.0, row_width_bytes=32.0)

    # Equijoin predicates
    optimizer.add_predicate(t_lineitem, "l_orderkey", t_orders, "o_orderkey", selectivity=0.001)
    optimizer.add_predicate(t_orders, "o_custkey", t_customer, "c_custkey", selectivity=0.005)
    optimizer.add_predicate(t_customer, "c_nationkey", t_nation, "n_nationkey", selectivity=0.04)

    plan = optimizer.optimize()
    assert plan is not None
    assert plan.total_cost > 0.0
    assert plan.estimated_rows > 0.0

    explain_str = plan.explain(0)
    assert "lineitem" in explain_str
    assert "orders" in explain_str
    assert "customer" in explain_str
    assert "nation" in explain_str


# ============================================================================
# Phase 283: Adaptive Query Execution (AQE) & Runtime Skew Re-Planning
# ============================================================================

def test_aqe_coordinator_and_skew_rebalancing():
    coord = opt.AQECoordinator(
        broadcast_threshold_bytes=10 * 1024 * 1024,
        broadcast_threshold_rows=50000,
        skew_factor=2.5,
        min_skew_rows=5000,
        target_partition_bytes=32 * 1024 * 1024,
    )

    # Test 1: Dynamic Join Conversion
    stage1 = opt.StageMetrics()
    stage1.stage_id = 1
    stage1.stage_name = "ScanNation"
    stage1.total_rows = 25
    stage1.total_bytes = 1024
    coord.record_stage_completion(stage1)

    update = coord.check_join_strategy_conversion(1, opt.PhysicalJoinType.HashJoinBuildLeft)
    assert update.action == opt.AdaptiveActionType.ConvertToBroadcastJoin
    assert update.new_join_op == opt.PhysicalJoinType.BroadcastHashJoin
    assert "converted to BroadcastHashJoin" in update.description

    # Test 2: Skew Detection & Partition Splitting
    stage2 = opt.StageMetrics()
    stage2.stage_id = 2
    stage2.stage_name = "HashShuffle"
    stage2.partitions = [
        opt.PartitionMetric(0, 1000, 64000, False),
        opt.PartitionMetric(1, 1100, 70400, False),
        opt.PartitionMetric(2, 950, 60800, False),
        opt.PartitionMetric(3, 40000, 2560000, False), # Heavy skew: 40k vs ~1k median
    ]
    stage2.total_rows = 43050
    coord.record_stage_completion(stage2)

    skew_update = coord.detect_and_split_skew(2)
    assert skew_update.action == opt.AdaptiveActionType.SplitSkewedPartition
    assert 3 in skew_update.affected_partitions
    assert skew_update.num_splits > 1

    tasks = coord.schedule_next_stage_tasks(2)
    assert len(tasks) > 4 # Partitions 0, 1, 2 + subpartitions for 3

    # Test 3: Partition Coalescing
    stage3 = opt.StageMetrics()
    stage3.stage_id = 3
    stage3.partitions = [
        opt.PartitionMetric(0, 100, 1024, False),
        opt.PartitionMetric(1, 150, 1536, False),
        opt.PartitionMetric(2, 200, 2048, False),
    ]
    coord.record_stage_completion(stage3)
    coalesced = coord.coalesce_partitions(3)
    assert len(coalesced) == 1
    assert coalesced[0].source_partitions == [0, 1, 2]


# ============================================================================
# Phase 284: Self-Tuning Secondary Indices & Automatic Materialized Views
# ============================================================================

def test_bit_sliced_index_and_materialized_views():
    # 1. Bit-Sliced Index
    bsi = opt.BitSlicedIndex(bit_width=16)
    data = np.array([12, 45, 67, 89, 120, 240, 500, 1024], dtype=np.uint32)
    bsi.build_from_numpy(data)
    assert bsi.num_rows == len(data)
    assert bsi.bit_width == 16

    # Test range evaluations
    lt_100 = np.array(bsi.evaluate_less_than(100), dtype=bool)
    expected_lt_100 = (data < 100)
    np.testing.assert_array_equal(lt_100, expected_lt_100)

    ge_120 = np.array(bsi.evaluate_greater_equal(120), dtype=bool)
    expected_ge_120 = (data >= 120)
    np.testing.assert_array_equal(ge_120, expected_ge_120)

    between_50_300 = np.array(bsi.evaluate_between(50, 300), dtype=bool)
    expected_between = (data >= 50) & (data <= 300)
    np.testing.assert_array_equal(between_50_300, expected_between)

    # Test Bit-Sliced popcount sum
    total_sum = bsi.compute_sum_all()
    assert total_sum == int(np.sum(data))

    # 2. Workload Analyzer
    analyzer = opt.WorkloadAnalyzer()
    for _ in range(8):
        analyzer.record_filter("orders", "total_price", ">", 0.1)
        analyzer.record_group_by("orders", "order_priority", "total_price", "SUM")

    recs = analyzer.recommend_indices("orders", min_frequency=5)
    assert "total_price" in recs

    mv_recs = analyzer.recommend_materialized_views("orders", min_frequency=3)
    assert len(mv_recs) >= 1
    assert mv_recs[0].group_col == "order_priority"

    # 3. Incremental Materialized View
    vdef = opt.ViewDefinition(
        view_name="mv_store_sales",
        source_table="sales",
        group_by_col="region",
        agg_col="amount",
        agg_op="SUM",
    )

    c_reg = Column.from_strings(["East", "West", "East", "Central"])
    c_reg.set_name("region")
    c_amt = Column.from_numpy(np.array([150.0, 300.0, 50.0, 200.0], dtype=np.float64))
    c_amt.set_name("amount")

    base_table = Table()
    base_table.add_column(c_reg)
    base_table.add_column(c_amt)

    engine = opt.MaterializedViewEngine()
    engine.register_view(vdef, base_table)

    can_rewrite, vname = engine.can_rewrite_query("sales", "region", "amount", "SUM")
    assert can_rewrite is True
    assert vname == "mv_store_sales"

    mv = engine.get_view("mv_store_sales")
    assert mv.num_rows == 3 # East, West, Central

    # Incremental update with new delta batch
    d_reg = Column.from_strings(["East", "South"])
    d_reg.set_name("region")
    d_amt = Column.from_numpy(np.array([100.0, 450.0], dtype=np.float64))
    d_amt.set_name("amount")

    delta_table = Table()
    delta_table.add_column(d_reg)
    delta_table.add_column(d_amt)

    engine.propagate_delta("sales", delta_table)
    assert mv.num_rows == 4 # East, West, Central, South
    assert mv.total_delta_rows_applied == 6


# ============================================================================
# Phase 285: Multi-Query Subexpression Merging & Shared-Memory Scan
# ============================================================================

def test_multi_query_optimizer_and_shared_scan():
    # 1. Multi-Query Subexpression Merging
    mqo = opt.MultiQueryOptimizer()

    # Query 1: Scan(events) -> Filter(type == 1) -> Project(ts, user)
    s1 = opt.QueryExprNode()
    s1.op = opt.QueryOpType.Scan; s1.table_name = "events"
    f1 = opt.QueryExprNode()
    f1.op = opt.QueryOpType.Filter; f1.expression = "type == 1"; f1.children = [s1]
    p1 = opt.QueryExprNode()
    p1.op = opt.QueryOpType.Project; p1.expression = "ts, user"; p1.children = [f1]
    mqo.add_query(p1)

    # Query 2: Scan(events) -> Filter(type == 1) -> Project(ts, payload)
    s2 = opt.QueryExprNode()
    s2.op = opt.QueryOpType.Scan; s2.table_name = "events"
    f2 = opt.QueryExprNode()
    f2.op = opt.QueryOpType.Filter; f2.expression = "type == 1"; f2.children = [s2]
    p2 = opt.QueryExprNode()
    p2.op = opt.QueryOpType.Project; p2.expression = "ts, payload"; p2.children = [f2]
    mqo.add_query(p2)

    merged = mqo.optimize()
    assert isinstance(merged, opt.MergedPlanDAG)
    assert merged.total_original_nodes == 6
    assert merged.shared_subexpressions_found >= 1
    assert merged.merged_nodes_count < 6
    assert merged.estimated_bandwidth_savings_pct > 0.0

    # 2. Shared-Memory Scan Pipeline
    pipeline = opt.SharedScanPipeline(chunk_size=256)
    c1 = pipeline.add_consumer("val", ">", 50.0)
    c2 = pipeline.add_consumer("val", "<=", 20.0)
    c3 = pipeline.add_consumer("val", ">=", 80.0)

    n_rows = 1000
    vals = [float(i % 100) for i in range(n_rows)]
    col = Column.from_numpy(np.array(vals, dtype=np.float64))
    col.set_name("val")
    src = Table()
    src.add_column(col)

    pipeline.execute_scan(src)
    assert pipeline.bandwidth_reduction_factor == 3.0
    assert pipeline.consumers[c1].matched_rows == 490
    assert pipeline.consumers[c2].matched_rows == 210
    assert pipeline.consumers[c3].matched_rows == 200
    assert pipeline.total_physical_bytes_read == n_rows * 8
    assert pipeline.total_logical_bytes_consumed == n_rows * 8 * 3
