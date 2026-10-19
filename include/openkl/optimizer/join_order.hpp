#pragma once

#include "openkl/core/types.hpp"
#include "openkl/optimizer/sketches.hpp"

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include <sstream>

namespace openkl {
namespace optimizer {

enum class PhysicalJoinType {
    Scan = 0,
    HashJoinBuildLeft,
    HashJoinBuildRight,
    BroadcastHashJoin,
    SortMergeJoin,
    CrossJoin
};

inline const char* physical_join_type_to_string(PhysicalJoinType type) {
    switch (type) {
        case PhysicalJoinType::Scan: return "Scan";
        case PhysicalJoinType::HashJoinBuildLeft: return "HashJoin(BuildLeft)";
        case PhysicalJoinType::HashJoinBuildRight: return "HashJoin(BuildRight)";
        case PhysicalJoinType::BroadcastHashJoin: return "BroadcastHashJoin";
        case PhysicalJoinType::SortMergeJoin: return "SortMergeJoin";
        case PhysicalJoinType::CrossJoin: return "CrossJoin";
        default: return "Unknown";
    }
}

struct JoinTable {
    uint32_t id{0};
    std::string name;
    double estimated_rows{1000.0};
    double row_width_bytes{64.0};
};

struct JoinPredicate {
    uint32_t left_table{0};
    std::string left_col;
    uint32_t right_table{0};
    std::string right_col;
    double selectivity{0.05}; // Default 5% equijoin selectivity
};

struct CostModelConfig {
    double cpu_hash_cost_ns{10.0};
    double cpu_probe_cost_ns{12.0};
    double cpu_comp_cost_ns{5.0};
    double mem_bandwidth_gb_s{100.0}; // 100 GB/s
    double broadcast_threshold_rows{50000.0};
    double cross_join_penalty{10000.0};
};

struct PlanNode {
    uint32_t subset_mask{0};
    PhysicalJoinType op{PhysicalJoinType::Scan};
    std::string table_name;
    double estimated_rows{0.0};
    double total_cost{0.0};
    std::shared_ptr<PlanNode> left;
    std::shared_ptr<PlanNode> right;
    std::vector<JoinPredicate> applied_predicates;

    std::string explain(int depth = 0) const;
};

class DPJoinOptimizer {
public:
    explicit DPJoinOptimizer(CostModelConfig config = CostModelConfig());
    ~DPJoinOptimizer() = default;

    // Build query graph
    uint32_t add_table(const std::string& name, double estimated_rows, double row_width_bytes = 64.0);
    void add_predicate(uint32_t left_table, const std::string& left_col,
                       uint32_t right_table, const std::string& right_col,
                       double selectivity = 0.05);

    // Optimize join order using exact DP-size algorithm
    std::shared_ptr<PlanNode> optimize();

    // Reset optimizer
    void clear();

    const std::vector<JoinTable>& tables() const { return tables_; }
    const std::vector<JoinPredicate>& predicates() const { return predicates_; }
    const CostModelConfig& config() const { return config_; }

private:
    CostModelConfig config_;
    std::vector<JoinTable> tables_;
    std::vector<JoinPredicate> predicates_;

    // Helpers
    bool are_connected(uint32_t mask_a, uint32_t mask_b, std::vector<JoinPredicate>& matching_preds) const;
    double compute_scan_cost(const JoinTable& table) const;
    double compute_join_cost(PhysicalJoinType op, double rows_left, double rows_right,
                             double width_left, double width_right, double rows_out) const;
};

} // namespace optimizer
} // namespace openkl
