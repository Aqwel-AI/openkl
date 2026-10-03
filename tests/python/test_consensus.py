"""
Tests for Phase 40: Distributed Consensus & Multi-Master ACID Metadata Coordinator (openkl.consensus).
"""

import pytest
import openkl as okl
from openkl.consensus import (
    RaftRole,
    TxStatus,
    LogEntry,
    TableMetadataRecord,
    CatalogStateMachine,
    TwoPhaseCommitTx,
    TwoPhaseCommitCoordinator,
    RaftNode,
    RaftCluster,
    ConsensusCoordinator,
    create_cluster,
)


def test_catalog_state_machine():
    """Verify in-memory replicated catalog state machine."""
    sm = CatalogStateMachine()
    assert sm.last_applied_index == 0
    assert sm.list_tables() == []

    # Apply CREATE_TABLE log entry
    e1 = LogEntry()
    e1.index = 1
    e1.term = 1
    e1.command = "CREATE_TABLE:users"
    e1.payload = "id:int64,email:string,age:int32"

    assert sm.apply(e1) is True
    assert sm.last_applied_index == 1
    assert sm.has_table("users")
    assert not sm.has_table("orders")

    meta = sm.get_table("users")
    assert meta.name == "users"
    assert meta.version == 1
    assert meta.column_names == ["id", "email", "age"]
    assert meta.column_types == ["int64", "string", "int32"]

    # Apply ALTER_TABLE
    e2 = LogEntry()
    e2.index = 2
    e2.term = 1
    e2.command = "ALTER_TABLE:users"
    assert sm.apply(e2) is True
    assert sm.get_table("users").version == 2

    # Apply DROP_TABLE
    e3 = LogEntry()
    e3.index = 3
    e3.term = 1
    e3.command = "DROP_TABLE:users"
    assert sm.apply(e3) is True
    assert not sm.has_table("users")
    assert sm.last_applied_index == 3


def test_two_phase_commit_coordinator():
    """Verify TwoPhaseCommitCoordinator prepare, commit, and abort mechanics."""
    coord = TwoPhaseCommitCoordinator()

    # 1. Successful 2PC transaction
    tx_id = "tx_001"
    coord.begin_transaction(tx_id, ["node-1", "node-2", "node-3"], "orders:id:int64")
    assert coord.get_status(tx_id) == TxStatus.Preparing

    assert coord.vote_prepare(tx_id, "node-1", True) is True
    assert coord.vote_prepare(tx_id, "node-2", True) is True
    assert not coord.can_commit(tx_id)  # node-3 has not voted yet

    assert coord.vote_prepare(tx_id, "node-3", True) is True
    assert coord.can_commit(tx_id)  # All participants voted yes
    assert coord.get_status(tx_id) == TxStatus.Prepared

    assert coord.execute_commit(tx_id) is True
    assert coord.get_status(tx_id) == TxStatus.Committed

    # 2. Aborted 2PC transaction (one participant votes No)
    tx_id_fail = "tx_002"
    coord.begin_transaction(tx_id_fail, ["node-1", "node-2"], "lineitem:l_id:int64")
    coord.vote_prepare(tx_id_fail, "node-1", True)
    coord.vote_prepare(tx_id_fail, "node-2", False)  # Veto

    assert not coord.can_commit(tx_id_fail)
    assert coord.get_status(tx_id_fail) == TxStatus.Aborted
    assert coord.execute_commit(tx_id_fail) is False


def test_raft_cluster_consensus_and_replication():
    """Verify Raft cluster leader election, log replication, and state machine consistency."""
    cluster = RaftCluster(node_count=3)
    assert cluster.node_ids() == ["node-1", "node-2", "node-3"]

    # Elect leader
    cluster.elect_leader("node-1")
    leader_id = cluster.leader_id()
    assert leader_id == "node-1"

    leader_node = cluster.get_node("node-1")
    assert leader_node.role == RaftRole.Leader
    assert leader_node.current_term >= 1

    # Propose new table via Raft log
    ok = cluster.propose("CREATE_TABLE:sensor_readings", "device_id:int64,temperature:float32,humidity:float32")
    assert ok is True

    # Check leader state machine
    assert leader_node.state_machine.has_table("sensor_readings")
    meta = leader_node.state_machine.get_table("sensor_readings")
    assert meta.column_names == ["device_id", "temperature", "humidity"]

    # Check follower replication
    follower_node = cluster.get_node("node-2")
    assert follower_node.state_machine.has_table("sensor_readings")

    # Distributed 2PC over Raft
    tx_ok = cluster.commit_distributed_transaction(
        tx_id="tx_sensors_01",
        participants=["node-1", "node-2", "node-3"],
        table_name="calibrations",
        cols=["sensor_id", "offset"],
        types=["int64", "float32"]
    )
    assert tx_ok is True
    assert leader_node.state_machine.has_table("calibrations")
    assert follower_node.state_machine.has_table("calibrations")


def test_raft_cluster_partition_tolerance_and_healing():
    """Verify quorum progress during network partition and catch-up on healing."""
    cluster = RaftCluster(node_count=3)
    cluster.elect_leader("node-1")
    assert cluster.leader_id() == "node-1"

    # Isolate node-3
    cluster.partition_node("node-3")
    assert cluster.is_partitioned("node-3") is True

    # Quorum (node-1, node-2 = 2/3) can still achieve consensus
    ok = cluster.propose("CREATE_TABLE:active_sessions", "session_id:string,user_id:int64")
    assert ok is True

    assert cluster.get_node("node-1").state_machine.has_table("active_sessions")
    assert cluster.get_node("node-2").state_machine.has_table("active_sessions")
    # Isolated node-3 must NOT have the table
    assert not cluster.get_node("node-3").state_machine.has_table("active_sessions")

    # Heal node-3 and resync cluster
    cluster.heal_node("node-3")
    assert cluster.is_partitioned("node-3") is False

    # Healed node catches up committed log
    assert cluster.get_node("node-3").state_machine.has_table("active_sessions")


def test_consensus_coordinator_and_dataframe_accessor():
    """Verify ConsensusCoordinator wrapper and df.consensus DataFrame replication."""
    cluster = create_cluster(node_count=3)
    coord = ConsensusCoordinator(cluster)
    assert coord.leader_id() != ""

    df = okl.DataFrame({
        "order_id": [1001, 1002, 1003],
        "customer_id": [501, 502, 503],
        "amount": [99.5, 149.0, 32.2]
    })

    # Test basic schema replication
    rep_ok = df.consensus.replicate(cluster=cluster, table_name="orders_df")
    assert rep_ok is True

    meta = coord.get_table_metadata("orders_df")
    assert meta is not None
    assert meta.name == "orders_df"
    assert "order_id" in meta.column_names
    assert "amount" in meta.column_names

    # Test 2PC replication
    tx_ok = df.consensus.replicate(cluster=cluster, table_name="orders_2pc", tx_id="tx_df_2pc_01")
    assert tx_ok is True
    assert coord.get_table_metadata("orders_2pc") is not None
