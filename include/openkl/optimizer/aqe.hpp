#pragma once

#include "openkl/core/types.hpp"
#include "openkl/optimizer/join_order.hpp"

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include <algorithm>
#include <sstream>

namespace openkl {
namespace optimizer {

struct PartitionMetric {
    uint32_t partition_id{0};
    uint64_t row_count{0};
    uint64_t byte_size{0};
    bool is_skewed{false};
};

struct StageMetrics {
    uint32_t stage_id{0};
    std::string stage_name;
    uint64_t total_rows{0};
    uint64_t total_bytes{0};
    std::vector<PartitionMetric> partitions;
    double execution_time_ms{0.0};
};

enum class AdaptiveActionType {
    None = 0,
    ConvertToBroadcastJoin,
    SplitSkewedPartition,
    CoalesceSmallPartitions
};

inline const char* adaptive_action_to_string(AdaptiveActionType type) {
    switch (type) {
        case AdaptiveActionType::None: return "None";
        case AdaptiveActionType::ConvertToBroadcastJoin: return "ConvertToBroadcastJoin";
        case AdaptiveActionType::SplitSkewedPartition: return "SplitSkewedPartition";
        case AdaptiveActionType::CoalesceSmallPartitions: return "CoalesceSmallPartitions";
        default: return "Unknown";
    }
}

struct AdaptivePlanUpdate {
    AdaptiveActionType action{AdaptiveActionType::None};
    uint32_t stage_id{0};
    std::string description;
    PhysicalJoinType new_join_op{PhysicalJoinType::Scan};
    std::vector<uint32_t> affected_partitions;
    uint32_t num_splits{1};
};

struct ExecutionTask {
    uint32_t task_id{0};
    uint32_t stage_id{0};
    std::vector<uint32_t> source_partitions;
    uint64_t estimated_rows{0};
    bool is_subpartition{false};
    uint32_t subpartition_index{0};
    uint32_t total_subpartitions{1};
};

class AQECoordinator {
public:
    explicit AQECoordinator(uint64_t broadcast_threshold_bytes = 10 * 1024 * 1024,
                            uint64_t broadcast_threshold_rows = 50000,
                            double skew_factor = 2.5,
                            uint64_t min_skew_rows = 10000,
                            uint64_t target_partition_bytes = 64 * 1024 * 1024);
    ~AQECoordinator() = default;

    // Stage lifecycle
    void register_stage(uint32_t stage_id, const std::string& name);
    void record_stage_completion(const StageMetrics& metrics);

    // Adaptive Optimization Rules
    AdaptivePlanUpdate check_join_strategy_conversion(uint32_t build_stage_id,
                                                      PhysicalJoinType current_join_type) const;

    AdaptivePlanUpdate detect_and_split_skew(uint32_t stage_id) const;

    std::vector<ExecutionTask> coalesce_partitions(uint32_t stage_id) const;

    // Plan execution task schedule
    std::vector<ExecutionTask> schedule_next_stage_tasks(uint32_t stage_id) const;

    // Metrics lookup
    const StageMetrics* get_stage_metrics(uint32_t stage_id) const;
    const std::vector<StageMetrics>& all_stage_metrics() const { return completed_stages_; }

    void reset();

private:
    uint64_t broadcast_threshold_bytes_{10 * 1024 * 1024};
    uint64_t broadcast_threshold_rows_{50000};
    double skew_factor_{2.5};
    uint64_t min_skew_rows_{10000};
    uint64_t target_partition_bytes_{64 * 1024 * 1024};

    std::vector<StageMetrics> completed_stages_;
};

} // namespace optimizer
} // namespace openkl
