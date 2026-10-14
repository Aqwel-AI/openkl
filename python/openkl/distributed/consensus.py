"""
OpenKL Distributed Consensus & Multi-Master ACID Metadata Coordinator (openkl.consensus).

Provides Raft-based distributed log consensus for cluster catalog coordination,
zero-downtime leader election, and distributed atomic 2-Phase Commit (2PC) protocols.
"""

from typing import List, Optional, Dict, Any, Tuple
from .. import _openkl

# Re-export core classes
RaftRole = _openkl.RaftRole
TxStatus = _openkl.TxStatus
LogEntry = _openkl.LogEntry
TableMetadataRecord = _openkl.TableMetadataRecord
CatalogStateMachine = _openkl.CatalogStateMachine
TwoPhaseCommitTx = _openkl.TwoPhaseCommitTx
TwoPhaseCommitCoordinator = _openkl.TwoPhaseCommitCoordinator
RaftNode = _openkl.RaftNode
RaftCluster = _openkl.RaftCluster


def create_cluster(node_count: int = 3) -> RaftCluster:
    """Create a new Raft consensus cluster with the specified number of nodes."""
    cluster = RaftCluster(node_count)
    cluster.elect_leader()
    return cluster


class ConsensusCoordinator:
    """High-level distributed consensus & multi-master catalog coordinator."""

    def __init__(self, cluster: Optional[RaftCluster] = None, node_count: int = 3):
        self.cluster = cluster if cluster is not None else create_cluster(node_count)

    def leader_id(self) -> str:
        """Return the current elected Raft leader node ID."""
        return self.cluster.leader_id()

    def node_ids(self) -> List[str]:
        """List all cluster node IDs."""
        return self.cluster.node_ids()

    def publish_schema(self, table_name: str, column_names: List[str], column_types: List[str]) -> bool:
        """
        Replicate a new table schema across the cluster using Raft consensus log.
        """
        cols_payload = ",".join(f"{c}:{t}" for c, t in zip(column_names, column_types))
        return self.cluster.propose(f"CREATE_TABLE:{table_name}", cols_payload)

    def execute_2pc(
        self,
        tx_id: str,
        table_name: str,
        column_names: List[str],
        column_types: List[str],
        participants: Optional[List[str]] = None,
    ) -> bool:
        """
        Execute an atomic distributed 2-Phase Commit (2PC) over the Raft cluster.
        """
        if participants is None:
            participants = self.node_ids()
        return self.cluster.commit_distributed_transaction(
            tx_id, participants, table_name, column_names, column_types
        )

    def get_table_metadata(self, table_name: str, node_id: Optional[str] = None) -> Optional[TableMetadataRecord]:
        """Fetch committed table metadata from a cluster node's state machine."""
        target_id = node_id or self.leader_id() or (self.node_ids()[0] if self.node_ids() else "")
        if not target_id:
            return None
        node = self.cluster.get_node(target_id)
        if not node or not node.state_machine.has_table(table_name):
            return None
        return node.state_machine.get_table(table_name)


class ConsensusAccessor:
    """DataFrame accessor for distributed catalog replication (df.consensus)."""

    def __init__(self, df):
        self._df = df

    def replicate(
        self,
        cluster: Optional[RaftCluster] = None,
        table_name: str = "replicated_table",
        tx_id: Optional[str] = None,
    ) -> bool:
        """
        Atomically replicate this DataFrame's schema across a Raft consensus cluster.
        """
        coord = ConsensusCoordinator(cluster=cluster)
        col_names = self._df.columns
        col_types = [str(self._df[c].dtype).replace("DataType.", "").lower() for c in col_names]

        if tx_id:
            return coord.execute_2pc(tx_id, table_name, col_names, col_types)
        return coord.publish_schema(table_name, col_names, col_types)
