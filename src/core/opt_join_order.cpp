#include "openkl/optimizer/join_order.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <stdexcept>

namespace openkl {
namespace optimizer {

std::string PlanNode::explain(int depth) const {
    std::ostringstream oss;
    std::string indent(depth * 2, ' ');
    oss << indent << "-> " << physical_join_type_to_string(op);
    if (op == PhysicalJoinType::Scan) {
        oss << " [" << table_name << "]";
    }
    oss << " (est_rows=" << std::fixed << std::setprecision(0) << estimated_rows
        << ", cost=" << std::setprecision(2) << total_cost << ")";

    if (!applied_predicates.empty()) {
        oss << " on [";
        for (size_t i = 0; i < applied_predicates.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << "T" << applied_predicates[i].left_table << "." << applied_predicates[i].left_col
                << " = "
                << "T" << applied_predicates[i].right_table << "." << applied_predicates[i].right_col;
        }
        oss << "]";
    }
    oss << "\n";

    if (left) {
        oss << left->explain(depth + 1);
    }
    if (right) {
        oss << right->explain(depth + 1);
    }
    return oss.str();
}

DPJoinOptimizer::DPJoinOptimizer(CostModelConfig config)
    : config_(config) {}

void DPJoinOptimizer::clear() {
    tables_.clear();
    predicates_.clear();
}

uint32_t DPJoinOptimizer::add_table(const std::string& name, double estimated_rows, double row_width_bytes) {
    if (tables_.size() >= 16) {
        throw std::runtime_error("DPJoinOptimizer supports up to 16 tables");
    }
    uint32_t id = static_cast<uint32_t>(tables_.size());
    tables_.push_back({id, name, std::max(1.0, estimated_rows), std::max(1.0, row_width_bytes)});
    return id;
}

void DPJoinOptimizer::add_predicate(uint32_t left_table, const std::string& left_col,
                                   uint32_t right_table, const std::string& right_col,
                                   double selectivity) {
    if (left_table >= tables_.size() || right_table >= tables_.size()) {
        throw std::out_of_range("Invalid table ID in join predicate");
    }
    double sel = std::max(1e-6, std::min(1.0, selectivity));
    predicates_.push_back({left_table, left_col, right_table, right_col, sel});
}

double DPJoinOptimizer::compute_scan_cost(const JoinTable& table) const {
    double bytes = table.estimated_rows * table.row_width_bytes;
    // Memory transfer time in nanoseconds
    double transfer_ns = (bytes / (config_.mem_bandwidth_gb_s * 1e9)) * 1e9;
    double cpu_process_ns = table.estimated_rows * 1.5; // 1.5 ns per row columnar decode
    return transfer_ns + cpu_process_ns;
}

double DPJoinOptimizer::compute_join_cost(PhysicalJoinType op, double rows_left, double rows_right,
                                         double width_left, double width_right, double rows_out) const {
    double out_bytes = rows_out * (width_left + width_right);
    double out_cost_ns = (out_bytes / (config_.mem_bandwidth_gb_s * 1e9)) * 1e9;

    switch (op) {
        case PhysicalJoinType::HashJoinBuildLeft: {
            double build_cost = rows_left * config_.cpu_hash_cost_ns;
            double probe_cost = rows_right * config_.cpu_probe_cost_ns;
            return build_cost + probe_cost + out_cost_ns;
        }
        case PhysicalJoinType::HashJoinBuildRight: {
            double build_cost = rows_right * config_.cpu_hash_cost_ns;
            double probe_cost = rows_left * config_.cpu_probe_cost_ns;
            return build_cost + probe_cost + out_cost_ns;
        }
        case PhysicalJoinType::BroadcastHashJoin: {
            double smaller_rows = std::min(rows_left, rows_right);
            double larger_rows = std::max(rows_left, rows_right);
            // Broadcast is cheaper because no repartitioning/shuffle is needed
            double build_cost = smaller_rows * (config_.cpu_hash_cost_ns * 0.8);
            double probe_cost = larger_rows * (config_.cpu_probe_cost_ns * 0.9);
            return build_cost + probe_cost + out_cost_ns;
        }
        case PhysicalJoinType::SortMergeJoin: {
            double sort_left = rows_left * std::log2(std::max(2.0, rows_left)) * config_.cpu_comp_cost_ns;
            double sort_right = rows_right * std::log2(std::max(2.0, rows_right)) * config_.cpu_comp_cost_ns;
            double merge_cost = (rows_left + rows_right) * config_.cpu_comp_cost_ns;
            return sort_left + sort_right + merge_cost + out_cost_ns;
        }
        case PhysicalJoinType::CrossJoin: {
            return (rows_left * rows_right) * config_.cpu_comp_cost_ns * config_.cross_join_penalty;
        }
        default:
            return 0.0;
    }
}

bool DPJoinOptimizer::are_connected(uint32_t mask_a, uint32_t mask_b,
                                    std::vector<JoinPredicate>& matching_preds) const {
    matching_preds.clear();
    for (const auto& pred : predicates_) {
        uint32_t bit_l = (1U << pred.left_table);
        uint32_t bit_r = (1U << pred.right_table);
        if (((mask_a & bit_l) && (mask_b & bit_r)) ||
            ((mask_a & bit_r) && (mask_b & bit_l))) {
            matching_preds.push_back(pred);
        }
    }
    return !matching_preds.empty();
}

std::shared_ptr<PlanNode> DPJoinOptimizer::optimize() {
    size_t N = tables_.size();
    if (N == 0) return nullptr;

    uint32_t total_subsets = 1U << N;
    std::vector<std::shared_ptr<PlanNode>> dp(total_subsets, nullptr);

    // 1. Base cases: Single table scans (size = 1)
    for (uint32_t i = 0; i < N; ++i) {
        uint32_t mask = 1U << i;
        auto node = std::make_shared<PlanNode>();
        node->subset_mask = mask;
        node->op = PhysicalJoinType::Scan;
        node->table_name = tables_[i].name;
        node->estimated_rows = tables_[i].estimated_rows;
        node->total_cost = compute_scan_cost(tables_[i]);
        dp[mask] = node;
    }

    // 2. DP-Size: iterate subset size s from 2 to N
    for (size_t s = 2; s <= N; ++s) {
        for (uint32_t mask = 1; mask < total_subsets; ++mask) {
#if defined(__GNUC__) || defined(__clang__)
            int popcnt = __builtin_popcount(mask);
#else
            int popcnt = 0;
            for (uint32_t tmp = mask; tmp > 0; tmp >>= 1) if (tmp & 1) popcnt++;
#endif
            if (popcnt != static_cast<int>(s)) continue;

            // Enumerate proper submasks s1 of mask
            bool found_connected = false;

            // Pass 1: Try connected joins
            for (uint32_t s1 = (mask - 1) & mask; s1 > 0; s1 = (s1 - 1) & mask) {
                uint32_t s2 = mask ^ s1;
                if (s1 > s2) continue; // symmetry breaking
                if (!dp[s1] || !dp[s2]) continue;

                std::vector<JoinPredicate> matching;
                if (!are_connected(s1, s2, matching)) continue;
                found_connected = true;

                double sel = 1.0;
                for (const auto& p : matching) sel *= p.selectivity;

                double r1 = dp[s1]->estimated_rows;
                double r2 = dp[s2]->estimated_rows;
                double rows_out = std::max(1.0, r1 * r2 * sel);

                // Candidates:
                // 1) HashJoin Build Left
                double cost_bl = dp[s1]->total_cost + dp[s2]->total_cost +
                                 compute_join_cost(PhysicalJoinType::HashJoinBuildLeft, r1, r2, 64, 64, rows_out);
                // 2) HashJoin Build Right
                double cost_br = dp[s1]->total_cost + dp[s2]->total_cost +
                                 compute_join_cost(PhysicalJoinType::HashJoinBuildRight, r1, r2, 64, 64, rows_out);
                // 3) Broadcast Join (if one of the sides is below threshold)
                double cost_bc = 1e20;
                if (r1 <= config_.broadcast_threshold_rows || r2 <= config_.broadcast_threshold_rows) {
                    cost_bc = dp[s1]->total_cost + dp[s2]->total_cost +
                              compute_join_cost(PhysicalJoinType::BroadcastHashJoin, r1, r2, 64, 64, rows_out);
                }
                // 4) SortMerge Join
                double cost_sm = dp[s1]->total_cost + dp[s2]->total_cost +
                                 compute_join_cost(PhysicalJoinType::SortMergeJoin, r1, r2, 64, 64, rows_out);

                PhysicalJoinType best_op = PhysicalJoinType::HashJoinBuildLeft;
                double best_cost = cost_bl;
                if (cost_br < best_cost) { best_cost = cost_br; best_op = PhysicalJoinType::HashJoinBuildRight; }
                if (cost_bc < best_cost) { best_cost = cost_bc; best_op = PhysicalJoinType::BroadcastHashJoin; }
                if (cost_sm < best_cost) { best_cost = cost_sm; best_op = PhysicalJoinType::SortMergeJoin; }

                if (!dp[mask] || best_cost < dp[mask]->total_cost) {
                    auto node = std::make_shared<PlanNode>();
                    node->subset_mask = mask;
                    node->op = best_op;
                    node->estimated_rows = rows_out;
                    node->total_cost = best_cost;
                    node->left = dp[s1];
                    node->right = dp[s2];
                    node->applied_predicates = matching;
                    dp[mask] = node;
                }
            }

            // Pass 2: If no connected partition, evaluate Cross Join fallback
            if (!found_connected && !dp[mask]) {
                for (uint32_t s1 = (mask - 1) & mask; s1 > 0; s1 = (s1 - 1) & mask) {
                    uint32_t s2 = mask ^ s1;
                    if (s1 > s2) continue;
                    if (!dp[s1] || !dp[s2]) continue;

                    double r1 = dp[s1]->estimated_rows;
                    double r2 = dp[s2]->estimated_rows;
                    double rows_out = r1 * r2;
                    double cost_cj = dp[s1]->total_cost + dp[s2]->total_cost +
                                     compute_join_cost(PhysicalJoinType::CrossJoin, r1, r2, 64, 64, rows_out);

                    if (!dp[mask] || cost_cj < dp[mask]->total_cost) {
                        auto node = std::make_shared<PlanNode>();
                        node->subset_mask = mask;
                        node->op = PhysicalJoinType::CrossJoin;
                        node->estimated_rows = rows_out;
                        node->total_cost = cost_cj;
                        node->left = dp[s1];
                        node->right = dp[s2];
                        dp[mask] = node;
                    }
                }
            }
        }
    }

    uint32_t full_mask = total_subsets - 1;
    return dp[full_mask];
}

} // namespace optimizer
} // namespace openkl
