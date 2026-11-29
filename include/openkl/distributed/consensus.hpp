#pragma once

#include <string>
#include <vector>
#include <unordered_map>
#include <memory>
#include <mutex>
#include <chrono>
#include <functional>
#include "openkl/core/types.hpp"
#include "openkl/core/table.hpp"

namespace openkl {
namespace consensus {

enum class RaftRole {
    Follower,
    Candidate,
    Leader
};

enum class TxStatus {
    Initiated,
    Preparing,
    Prepared,
    Committed,
    Aborted
};

struct LogEntry {
    uint64_t term = 0;
    uint64_t index = 0;
    std::string command; // e.g. "CREATE_TABLE", "DROP_TABLE", "COMMIT_TX"
    std::string payload; // Serialized metadata or payload
};

struct RequestVoteArgs {
    uint64_t term = 0;
    std::string candidate_id;
    uint64_t last_log_index = 0;
    uint64_t last_log_term = 0;
};

struct RequestVoteReply {
    uint64_t term = 0;
    bool vote_granted = false;
};

struct AppendEntriesArgs {
    uint64_t term = 0;
    std::string leader_id;
    uint64_t prev_log_index = 0;
    uint64_t prev_log_term = 0;
    std::vector<LogEntry> entries;
    uint64_t leader_commit = 0;
};

struct AppendEntriesReply {
    uint64_t term = 0;
    bool success = false;
    uint64_t match_index = 0;
};

struct TableMetadataRecord {
    std::string name;
    std::vector<std::string> column_names;
    std::vector<std::string> column_types;
    uint64_t version = 1;
    std::string storage_location;
};

class CatalogStateMachine {
public:
    CatalogStateMachine();

    bool apply(const LogEntry& entry);
    bool has_table(const std::string& name) const;
    TableMetadataRecord get_table(const std::string& name) const;
    std::vector<std::string> list_tables() const;
    uint64_t last_applied_index() const { return last_applied_index_; }

private:
    mutable std::mutex mutex_;
    uint64_t last_applied_index_ = 0;
    std::unordered_map<std::string, TableMetadataRecord> tables_;
};

struct TwoPhaseCommitTx {
    std::string tx_id;
    std::vector<std::string> participants;
    std::string metadata_delta;
    TxStatus status = TxStatus::Initiated;
    std::unordered_map<std::string, bool> votes;
    std::chrono::steady_clock::time_point start_time;
};

class RaftNode;

class RaftNode : public std::enable_shared_from_this<RaftNode> {
public:
    explicit RaftNode(std::string node_id, std::vector<std::string> peers = {});

    const std::string& node_id() const { return node_id_; }
    RaftRole role() const { return role_; }
    uint64_t current_term() const { return current_term_; }
    const std::string& voted_for() const { return voted_for_; }
    uint64_t commit_index() const { return commit_index_; }
    uint64_t last_log_index() const;
    uint64_t last_log_term() const;
    size_t log_size() const { return log_.size(); }
    const std::vector<LogEntry>& get_log() const { return log_; }

    void add_peer(const std::string& peer_id);
    void set_role(RaftRole new_role);

    // Raft RPC handlers
    RequestVoteReply handle_request_vote(const RequestVoteArgs& args);
    AppendEntriesReply handle_append_entries(const AppendEntriesArgs& args);

    // Election and replication triggers
    void start_election();
    bool propose(const std::string& command, const std::string& payload);
    void advance_commit_index(uint64_t new_commit_index);

    // State machine access
    std::shared_ptr<CatalogStateMachine> state_machine() const { return state_machine_; }

    // RPC Sender hooks (connected by cluster simulator or network)
    std::function<RequestVoteReply(const std::string& peer, const RequestVoteArgs&)> rpc_send_vote;
    std::function<AppendEntriesReply(const std::string& peer, const AppendEntriesArgs&)> rpc_send_append;

    // Leader heartbeat broadcast
    void broadcast_heartbeats();

private:
    mutable std::mutex mutex_;
    std::string node_id_;
    std::vector<std::string> peers_;
    RaftRole role_ = RaftRole::Follower;

    uint64_t current_term_ = 0;
    std::string voted_for_ = "";
    std::vector<LogEntry> log_; // 1-indexed conceptually, log_[0] is dummy index 0

    uint64_t commit_index_ = 0;
    uint64_t last_applied_ = 0;

    // Leader state
    std::unordered_map<std::string, uint64_t> next_index_;
    std::unordered_map<std::string, uint64_t> match_index_;

    std::shared_ptr<CatalogStateMachine> state_machine_;
};

class TwoPhaseCommitCoordinator {
public:
    TwoPhaseCommitCoordinator();

    std::string begin_transaction(const std::string& tx_id,
                                  const std::vector<std::string>& participants,
                                  const std::string& metadata_delta);
    bool vote_prepare(const std::string& tx_id, const std::string& participant_id, bool vote);
    bool can_commit(const std::string& tx_id) const;
    bool execute_commit(const std::string& tx_id);
    bool execute_abort(const std::string& tx_id);
    TxStatus get_status(const std::string& tx_id) const;
    TwoPhaseCommitTx get_transaction(const std::string& tx_id) const;

private:
    mutable std::mutex mutex_;
    std::unordered_map<std::string, TwoPhaseCommitTx> transactions_;
};

class RaftCluster {
public:
    explicit RaftCluster(size_t node_count = 3);

    std::shared_ptr<RaftNode> get_node(const std::string& node_id) const;
    std::vector<std::string> node_ids() const;
    std::string leader_id() const;

    // Simulation steps
    void elect_leader(const std::string& candidate_id = "");
    bool propose(const std::string& command, const std::string& payload);
    void sync_cluster();

    // Fault injection
    void partition_node(const std::string& node_id);
    void heal_node(const std::string& node_id);
    bool is_partitioned(const std::string& node_id) const;

    // Distributed 2PC over Raft
    bool commit_distributed_transaction(const std::string& tx_id,
                                        const std::vector<std::string>& participants,
                                        const std::string& table_name,
                                        const std::vector<std::string>& cols,
                                        const std::vector<std::string>& types);

    TwoPhaseCommitCoordinator& tpc_coordinator() { return tpc_coord_; }

private:
    void wire_network();

    mutable std::mutex mutex_;
    std::unordered_map<std::string, std::shared_ptr<RaftNode>> nodes_;
    std::unordered_map<std::string, bool> partitioned_;
    TwoPhaseCommitCoordinator tpc_coord_;
};

} // namespace consensus
} // namespace openkl
