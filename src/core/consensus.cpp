#include "openkl/distributed/consensus.hpp"
#include <algorithm>
#include <sstream>
#include <iostream>

namespace openkl {
namespace consensus {

// =============================================================================
// CatalogStateMachine Implementation
// =============================================================================

CatalogStateMachine::CatalogStateMachine() = default;

bool CatalogStateMachine::apply(const LogEntry& entry) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (entry.index <= last_applied_index_) {
        return true;
    }

    // Commands format:
    // "CREATE_TABLE:<name>" with payload "col1:type1,col2:type2,..."
    // "DROP_TABLE:<name>"
    if (entry.command.rfind("CREATE_TABLE:", 0) == 0) {
        std::string tbl_name = entry.command.substr(13);
        TableMetadataRecord rec;
        rec.name = tbl_name;
        rec.version = 1;
        rec.storage_location = "lakehouse://" + tbl_name;

        // Parse columns from payload: "id:int64,score:float32,name:string"
        std::istringstream ss(entry.payload);
        std::string token;
        while (std::getline(ss, token, ',')) {
            size_t colon = token.find(':');
            if (colon != std::string::npos) {
                rec.column_names.push_back(token.substr(0, colon));
                rec.column_types.push_back(token.substr(colon + 1));
            } else if (!token.empty()) {
                rec.column_names.push_back(token);
                rec.column_types.push_back("float32");
            }
        }
        tables_[tbl_name] = rec;
    } else if (entry.command.rfind("DROP_TABLE:", 0) == 0) {
        std::string tbl_name = entry.command.substr(11);
        tables_.erase(tbl_name);
    } else if (entry.command.rfind("ALTER_TABLE:", 0) == 0) {
        std::string tbl_name = entry.command.substr(12);
        auto it = tables_.find(tbl_name);
        if (it != tables_.end()) {
            it->second.version++;
        }
    }

    last_applied_index_ = entry.index;
    return true;
}

bool CatalogStateMachine::has_table(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tables_.find(name) != tables_.end();
}

TableMetadataRecord CatalogStateMachine::get_table(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = tables_.find(name);
    if (it != tables_.end()) {
        return it->second;
    }
    return TableMetadataRecord{};
}

std::vector<std::string> CatalogStateMachine::list_tables() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::string> names;
    names.reserve(tables_.size());
    for (const auto& kv : tables_) {
        names.push_back(kv.first);
    }
    std::sort(names.begin(), names.end());
    return names;
}

// =============================================================================
// RaftNode Implementation
// =============================================================================

RaftNode::RaftNode(std::string node_id, std::vector<std::string> peers)
    : node_id_(std::move(node_id)), peers_(std::move(peers)) {
    // 1-indexed log: slot 0 is a dummy entry
    LogEntry dummy;
    dummy.term = 0;
    dummy.index = 0;
    dummy.command = "";
    dummy.payload = "";
    log_.push_back(dummy);

    state_machine_ = std::make_shared<CatalogStateMachine>();
}

uint64_t RaftNode::last_log_index() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return log_.empty() ? 0 : log_.size() - 1;
}

uint64_t RaftNode::last_log_term() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return log_.empty() ? 0 : log_.back().term;
}

void RaftNode::add_peer(const std::string& peer_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (std::find(peers_.begin(), peers_.end(), peer_id) == peers_.end()) {
        peers_.push_back(peer_id);
    }
}

void RaftNode::set_role(RaftRole new_role) {
    std::lock_guard<std::mutex> lock(mutex_);
    role_ = new_role;
}

RequestVoteReply RaftNode::handle_request_vote(const RequestVoteArgs& args) {
    std::lock_guard<std::mutex> lock(mutex_);
    RequestVoteReply reply;
    reply.term = current_term_;
    reply.vote_granted = false;

    // 1. Term check
    if (args.term < current_term_) {
        return reply;
    }

    if (args.term > current_term_) {
        current_term_ = args.term;
        role_ = RaftRole::Follower;
        voted_for_ = "";
    }

    // 2. Voting check: can vote if voted_for is null or matches candidate
    bool can_vote = (voted_for_.empty() || voted_for_ == args.candidate_id);

    // 3. Log up-to-date check
    uint64_t my_last_index = log_.size() - 1;
    uint64_t my_last_term = log_[my_last_index].term;

    bool log_ok = (args.last_log_term > my_last_term) ||
                  (args.last_log_term == my_last_term && args.last_log_index >= my_last_index);

    if (can_vote && log_ok) {
        voted_for_ = args.candidate_id;
        reply.vote_granted = true;
    }

    reply.term = current_term_;
    return reply;
}

AppendEntriesReply RaftNode::handle_append_entries(const AppendEntriesArgs& args) {
    std::lock_guard<std::mutex> lock(mutex_);
    AppendEntriesReply reply;
    reply.term = current_term_;
    reply.success = false;
    reply.match_index = 0;

    // 1. Reply false if term < current_term_
    if (args.term < current_term_) {
        return reply;
    }

    // If term > current_term_, step down
    if (args.term > current_term_) {
        current_term_ = args.term;
        role_ = RaftRole::Follower;
        voted_for_ = "";
    } else if (role_ == RaftRole::Candidate) {
        role_ = RaftRole::Follower;
    }

    // 2. Check if log contains entry at prev_log_index with matching term
    if (args.prev_log_index >= log_.size()) {
        return reply;
    }

    if (log_[args.prev_log_index].term != args.prev_log_term) {
        return reply;
    }

    // 3. Insert or overwrite entries
    uint64_t insert_idx = args.prev_log_index + 1;
    for (const auto& entry : args.entries) {
        if (insert_idx < log_.size()) {
            if (log_[insert_idx].term != entry.term) {
                log_.erase(log_.begin() + insert_idx, log_.end());
                log_.push_back(entry);
            } else {
                log_[insert_idx] = entry;
            }
        } else {
            log_.push_back(entry);
        }
        insert_idx++;
    }

    // 4. Update commit index
    if (args.leader_commit > commit_index_) {
        commit_index_ = std::min(args.leader_commit, static_cast<uint64_t>(log_.size() - 1));
        // Apply to state machine
        while (last_applied_ < commit_index_) {
            last_applied_++;
            if (last_applied_ < log_.size()) {
                state_machine_->apply(log_[last_applied_]);
            }
        }
    }

    reply.success = true;
    reply.match_index = log_.size() - 1;
    reply.term = current_term_;
    return reply;
}

void RaftNode::start_election() {
    std::vector<std::string> peers_copy;
    uint64_t term_for_election;
    uint64_t last_idx;
    uint64_t last_term;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        role_ = RaftRole::Candidate;
        current_term_++;
        voted_for_ = node_id_;
        term_for_election = current_term_;
        last_idx = log_.size() - 1;
        last_term = log_[last_idx].term;
        peers_copy = peers_;
    }

    size_t votes = 1; // Vote for self
    size_t total_nodes = peers_copy.size() + 1;
    size_t majority = total_nodes / 2 + 1;

    for (const auto& peer : peers_copy) {
        if (rpc_send_vote) {
            RequestVoteArgs args;
            args.term = term_for_election;
            args.candidate_id = node_id_;
            args.last_log_index = last_idx;
            args.last_log_term = last_term;

            RequestVoteReply rep = rpc_send_vote(peer, args);
            if (rep.vote_granted) {
                votes++;
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (role_ == RaftRole::Candidate && votes >= majority) {
            role_ = RaftRole::Leader;
            for (const auto& p : peers_) {
                next_index_[p] = log_.size();
                match_index_[p] = 0;
            }
        }
    }

    if (role() == RaftRole::Leader) {
        broadcast_heartbeats();
    }
}

bool RaftNode::propose(const std::string& command, const std::string& payload) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (role_ != RaftRole::Leader) {
            return false;
        }

        LogEntry entry;
        entry.term = current_term_;
        entry.index = log_.size();
        entry.command = command;
        entry.payload = payload;
        log_.push_back(entry);
    }

    broadcast_heartbeats();
    return true;
}

void RaftNode::advance_commit_index(uint64_t new_commit_index) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (new_commit_index > commit_index_ && new_commit_index < log_.size()) {
        commit_index_ = new_commit_index;
        while (last_applied_ < commit_index_) {
            last_applied_++;
            state_machine_->apply(log_[last_applied_]);
        }
    }
}

void RaftNode::broadcast_heartbeats() {
    std::vector<std::string> peers_copy;
    uint64_t term_copy;
    uint64_t commit_copy;
    std::vector<LogEntry> log_copy;
    std::unordered_map<std::string, uint64_t> next_idx_copy;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (role_ != RaftRole::Leader) return;
        peers_copy = peers_;
        term_copy = current_term_;
        commit_copy = commit_index_;
        log_copy = log_;
        next_idx_copy = next_index_;
    }

    for (const auto& peer : peers_copy) {
        if (!rpc_send_append) continue;

        uint64_t p_next = next_idx_copy.count(peer) ? next_idx_copy[peer] : log_copy.size();
        if (p_next == 0) p_next = 1;
        uint64_t prev_idx = p_next - 1;
        uint64_t prev_term = (prev_idx < log_copy.size()) ? log_copy[prev_idx].term : 0;

        AppendEntriesArgs args;
        args.term = term_copy;
        args.leader_id = node_id_;
        args.prev_log_index = prev_idx;
        args.prev_log_term = prev_term;
        args.leader_commit = commit_copy;

        for (size_t i = p_next; i < log_copy.size(); ++i) {
            args.entries.push_back(log_copy[i]);
        }

        AppendEntriesReply reply = rpc_send_append(peer, args);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (reply.success) {
                next_index_[peer] = reply.match_index + 1;
                match_index_[peer] = reply.match_index;
            } else if (reply.term > current_term_) {
                current_term_ = reply.term;
                role_ = RaftRole::Follower;
                voted_for_ = "";
                return;
            } else {
                if (next_index_[peer] > 1) {
                    next_index_[peer]--;
                }
            }
        }
    }

    // Check if leader commit index can advance
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (role_ != RaftRole::Leader) return;

        size_t total_nodes = peers_.size() + 1;
        size_t majority = total_nodes / 2 + 1;

        for (uint64_t N = log_.size() - 1; N > commit_index_; --N) {
            if (log_[N].term != current_term_) continue;

            size_t count = 1; // Self matches
            for (const auto& p : peers_) {
                if (match_index_[p] >= N) {
                    count++;
                }
            }

            if (count >= majority) {
                commit_index_ = N;
                while (last_applied_ < commit_index_) {
                    last_applied_++;
                    state_machine_->apply(log_[last_applied_]);
                }
                break;
            }
        }
    }
}

// =============================================================================
// TwoPhaseCommitCoordinator Implementation
// =============================================================================

TwoPhaseCommitCoordinator::TwoPhaseCommitCoordinator() = default;

std::string TwoPhaseCommitCoordinator::begin_transaction(const std::string& tx_id,
                                                         const std::vector<std::string>& participants,
                                                         const std::string& metadata_delta) {
    std::lock_guard<std::mutex> lock(mutex_);
    TwoPhaseCommitTx tx;
    tx.tx_id = tx_id;
    tx.participants = participants;
    tx.metadata_delta = metadata_delta;
    tx.status = TxStatus::Preparing;
    tx.start_time = std::chrono::steady_clock::now();

    for (const auto& p : participants) {
        tx.votes[p] = false;
    }

    transactions_[tx_id] = tx;
    return tx_id;
}

bool TwoPhaseCommitCoordinator::vote_prepare(const std::string& tx_id,
                                             const std::string& participant_id,
                                             bool vote) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = transactions_.find(tx_id);
    if (it == transactions_.end() || it->second.status != TxStatus::Preparing) {
        return false;
    }

    it->second.votes[participant_id] = vote;
    if (!vote) {
        it->second.status = TxStatus::Aborted;
        return false;
    }

    // Check if all participants voted prepare
    bool all_prepared = true;
    for (const auto& p : it->second.participants) {
        if (!it->second.votes[p]) {
            all_prepared = false;
            break;
        }
    }

    if (all_prepared) {
        it->second.status = TxStatus::Prepared;
    }
    return true;
}

bool TwoPhaseCommitCoordinator::can_commit(const std::string& tx_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = transactions_.find(tx_id);
    return (it != transactions_.end() && it->second.status == TxStatus::Prepared);
}

bool TwoPhaseCommitCoordinator::execute_commit(const std::string& tx_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = transactions_.find(tx_id);
    if (it == transactions_.end() || it->second.status != TxStatus::Prepared) {
        return false;
    }
    it->second.status = TxStatus::Committed;
    return true;
}

bool TwoPhaseCommitCoordinator::execute_abort(const std::string& tx_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = transactions_.find(tx_id);
    if (it == transactions_.end()) {
        return false;
    }
    it->second.status = TxStatus::Aborted;
    return true;
}

TxStatus TwoPhaseCommitCoordinator::get_status(const std::string& tx_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = transactions_.find(tx_id);
    return (it != transactions_.end()) ? it->second.status : TxStatus::Aborted;
}

TwoPhaseCommitTx TwoPhaseCommitCoordinator::get_transaction(const std::string& tx_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = transactions_.find(tx_id);
    return (it != transactions_.end()) ? it->second : TwoPhaseCommitTx{};
}

// =============================================================================
// RaftCluster Implementation
// =============================================================================

RaftCluster::RaftCluster(size_t node_count) {
    std::vector<std::string> ids;
    ids.reserve(node_count);
    for (size_t i = 1; i <= node_count; ++i) {
        ids.push_back("node-" + std::to_string(i));
    }

    for (const auto& id : ids) {
        std::vector<std::string> peer_ids;
        for (const auto& other : ids) {
            if (other != id) peer_ids.push_back(other);
        }
        nodes_[id] = std::make_shared<RaftNode>(id, peer_ids);
        partitioned_[id] = false;
    }

    wire_network();
}

std::shared_ptr<RaftNode> RaftCluster::get_node(const std::string& node_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = nodes_.find(node_id);
    return (it != nodes_.end()) ? it->second : nullptr;
}

std::vector<std::string> RaftCluster::node_ids() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::string> res;
    for (const auto& kv : nodes_) res.push_back(kv.first);
    std::sort(res.begin(), res.end());
    return res;
}

std::string RaftCluster::leader_id() const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& kv : nodes_) {
        if (kv.second->role() == RaftRole::Leader && !partitioned_.at(kv.first)) {
            return kv.first;
        }
    }
    return "";
}

void RaftCluster::wire_network() {
    for (auto& kv : nodes_) {
        auto sender = kv.second;
        std::string src_id = kv.first;

        sender->rpc_send_vote = [this, src_id](const std::string& peer, const RequestVoteArgs& args) -> RequestVoteReply {
            RequestVoteReply rep;
            rep.vote_granted = false;
            rep.term = args.term;

            std::shared_ptr<RaftNode> target = nullptr;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (partitioned_[src_id] || partitioned_[peer]) {
                    return rep;
                }
                auto it = nodes_.find(peer);
                if (it != nodes_.end()) target = it->second;
            }

            if (target) {
                return target->handle_request_vote(args);
            }
            return rep;
        };

        sender->rpc_send_append = [this, src_id](const std::string& peer, const AppendEntriesArgs& args) -> AppendEntriesReply {
            AppendEntriesReply rep;
            rep.success = false;
            rep.term = args.term;
            rep.match_index = 0;

            std::shared_ptr<RaftNode> target = nullptr;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (partitioned_[src_id] || partitioned_[peer]) {
                    return rep;
                }
                auto it = nodes_.find(peer);
                if (it != nodes_.end()) target = it->second;
            }

            if (target) {
                return target->handle_append_entries(args);
            }
            return rep;
        };
    }
}

void RaftCluster::elect_leader(const std::string& candidate_id) {
    std::string cid = candidate_id;
    if (cid.empty()) {
        auto ids = node_ids();
        if (!ids.empty()) cid = ids[0];
    }

    auto node = get_node(cid);
    if (node && !is_partitioned(cid)) {
        node->start_election();
    }
}

bool RaftCluster::propose(const std::string& command, const std::string& payload) {
    std::string lid = leader_id();
    if (lid.empty()) return false;
    auto lnode = get_node(lid);
    if (!lnode) return false;

    bool ok = lnode->propose(command, payload);
    sync_cluster();
    return ok;
}

void RaftCluster::sync_cluster() {
    std::string lid = leader_id();
    if (lid.empty()) return;
    auto lnode = get_node(lid);
    if (lnode) {
        lnode->broadcast_heartbeats();
    }
}

void RaftCluster::partition_node(const std::string& node_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    partitioned_[node_id] = true;
}

void RaftCluster::heal_node(const std::string& node_id) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        partitioned_[node_id] = false;
    }
    sync_cluster();
}

bool RaftCluster::is_partitioned(const std::string& node_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = partitioned_.find(node_id);
    return (it != partitioned_.end()) ? it->second : false;
}

bool RaftCluster::commit_distributed_transaction(const std::string& tx_id,
                                                 const std::vector<std::string>& participants,
                                                 const std::string& table_name,
                                                 const std::vector<std::string>& cols,
                                                 const std::vector<std::string>& types) {
    std::ostringstream payload_ss;
    for (size_t i = 0; i < cols.size(); ++i) {
        if (i > 0) payload_ss << ",";
        payload_ss << cols[i] << ":" << (i < types.size() ? types[i] : "float32");
    }
    std::string payload = payload_ss.str();

    // 1. Begin 2PC
    tpc_coord_.begin_transaction(tx_id, participants, payload);

    // 2. Prepare Phase: vote across participants
    for (const auto& p : participants) {
        bool node_ok = (!is_partitioned(p) && get_node(p) != nullptr);
        tpc_coord_.vote_prepare(tx_id, p, node_ok);
    }

    if (!tpc_coord_.can_commit(tx_id)) {
        tpc_coord_.execute_abort(tx_id);
        return false;
    }

    // 3. Commit Phase: replicate via Raft log
    std::string cmd = "CREATE_TABLE:" + table_name;
    bool raft_ok = propose(cmd, payload);
    if (!raft_ok) {
        tpc_coord_.execute_abort(tx_id);
        return false;
    }

    tpc_coord_.execute_commit(tx_id);
    return true;
}

} // namespace consensus
} // namespace openkl
