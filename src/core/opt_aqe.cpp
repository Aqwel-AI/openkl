#include "openkl/optimizer/aqe.hpp"
#include <algorithm>
#include <numeric>
#include <cmath>

namespace openkl {
namespace optimizer {

AQECoordinator::AQECoordinator(uint64_t broadcast_threshold_bytes,
                               uint64_t broadcast_threshold_rows,
                               double skew_factor,
                               uint64_t min_skew_rows,
                               uint64_t target_partition_bytes)
    : broadcast_threshold_bytes_(broadcast_threshold_bytes),
      broadcast_threshold_rows_(broadcast_threshold_rows),
      skew_factor_(skew_factor),
      min_skew_rows_(min_skew_rows),
      target_partition_bytes_(target_partition_bytes) {}

void AQECoordinator::reset() {
    completed_stages_.clear();
}

void AQECoordinator::register_stage(uint32_t stage_id, const std::string& name) {
    // Stage stub if not yet completed
}

void AQECoordinator::record_stage_completion(const StageMetrics& metrics) {
    // If already exists, replace, otherwise append
    for (auto& s : completed_stages_) {
        if (s.stage_id == metrics.stage_id) {
            s = metrics;
            return;
        }
    }
    completed_stages_.push_back(metrics);
}

const StageMetrics* AQECoordinator::get_stage_metrics(uint32_t stage_id) const {
    for (const auto& s : completed_stages_) {
        if (s.stage_id == stage_id) return &s;
    }
    return nullptr;
}

AdaptivePlanUpdate AQECoordinator::check_join_strategy_conversion(uint32_t build_stage_id,
                                                                 PhysicalJoinType current_join_type) const {
    AdaptivePlanUpdate update;
    update.stage_id = build_stage_id;
    update.action = AdaptiveActionType::None;
    update.new_join_op = current_join_type;

    const StageMetrics* metrics = get_stage_metrics(build_stage_id);
    if (!metrics) return update;

    // Check if build side is small enough to broadcast
    if (metrics->total_rows <= broadcast_threshold_rows_ ||
        metrics->total_bytes <= broadcast_threshold_bytes_) {
        if (current_join_type == PhysicalJoinType::HashJoinBuildLeft ||
            current_join_type == PhysicalJoinType::HashJoinBuildRight ||
            current_join_type == PhysicalJoinType::SortMergeJoin) {
            update.action = AdaptiveActionType::ConvertToBroadcastJoin;
            update.new_join_op = PhysicalJoinType::BroadcastHashJoin;
            update.description = "Build side size (" + std::to_string(metrics->total_rows) +
                                 " rows, " + std::to_string(metrics->total_bytes) +
                                 " bytes) is below broadcast threshold; converted to BroadcastHashJoin";
        }
    }
    return update;
}

AdaptivePlanUpdate AQECoordinator::detect_and_split_skew(uint32_t stage_id) const {
    AdaptivePlanUpdate update;
    update.stage_id = stage_id;
    update.action = AdaptiveActionType::None;

    const StageMetrics* metrics = get_stage_metrics(stage_id);
    if (!metrics || metrics->partitions.size() <= 1) return update;

    std::vector<uint64_t> non_empty_sizes;
    for (const auto& p : metrics->partitions) {
        if (p.row_count > 0) non_empty_sizes.push_back(p.row_count);
    }
    if (non_empty_sizes.empty()) return update;

    std::sort(non_empty_sizes.begin(), non_empty_sizes.end());
    uint64_t median = non_empty_sizes[non_empty_sizes.size() / 2];
    uint64_t skew_threshold = std::max(min_skew_rows_,
                                       static_cast<uint64_t>(static_cast<double>(median) * skew_factor_));

    std::vector<uint32_t> skewed_parts;
    uint32_t max_split = 1;
    for (const auto& p : metrics->partitions) {
        if (p.row_count > skew_threshold) {
            skewed_parts.push_back(p.partition_id);
            uint32_t splits = static_cast<uint32_t>(std::ceil(static_cast<double>(p.row_count) /
                                                              (median > 0 ? static_cast<double>(median) : static_cast<double>(min_skew_rows_))));
            max_split = std::max(max_split, splits);
        }
    }

    if (!skewed_parts.empty()) {
        update.action = AdaptiveActionType::SplitSkewedPartition;
        update.affected_partitions = skewed_parts;
        update.num_splits = max_split;
        update.description = "Detected " + std::to_string(skewed_parts.size()) +
                             " skewed partitions exceeding threshold " + std::to_string(skew_threshold) +
                             " rows; splitting into sub-partitions";
    }

    return update;
}

std::vector<ExecutionTask> AQECoordinator::coalesce_partitions(uint32_t stage_id) const {
    const StageMetrics* metrics = get_stage_metrics(stage_id);
    if (!metrics || metrics->partitions.empty()) return {};

    std::vector<ExecutionTask> tasks;
    uint32_t task_id_counter = 0;

    std::vector<uint32_t> current_parts;
    uint64_t current_bytes = 0;
    uint64_t current_rows = 0;

    for (const auto& p : metrics->partitions) {
        if (!current_parts.empty() && (current_bytes + p.byte_size > target_partition_bytes_)) {
            // Emit task
            ExecutionTask task;
            task.task_id = task_id_counter++;
            task.stage_id = stage_id;
            task.source_partitions = current_parts;
            task.estimated_rows = current_rows;
            task.is_subpartition = false;
            tasks.push_back(task);

            current_parts.clear();
            current_bytes = 0;
            current_rows = 0;
        }

        current_parts.push_back(p.partition_id);
        current_bytes += p.byte_size;
        current_rows += p.row_count;
    }

    if (!current_parts.empty()) {
        ExecutionTask task;
        task.task_id = task_id_counter++;
        task.stage_id = stage_id;
        task.source_partitions = current_parts;
        task.estimated_rows = current_rows;
        task.is_subpartition = false;
        tasks.push_back(task);
    }

    return tasks;
}

std::vector<ExecutionTask> AQECoordinator::schedule_next_stage_tasks(uint32_t stage_id) const {
    const StageMetrics* metrics = get_stage_metrics(stage_id);
    if (!metrics) return {};

    AdaptivePlanUpdate skew_info = detect_and_split_skew(stage_id);
    std::unordered_map<uint32_t, uint32_t> split_map;
    if (skew_info.action == AdaptiveActionType::SplitSkewedPartition) {
        for (uint32_t pid : skew_info.affected_partitions) {
            split_map[pid] = skew_info.num_splits;
        }
    }

    std::vector<ExecutionTask> tasks;
    uint32_t task_id_counter = 0;

    for (const auto& p : metrics->partitions) {
        auto it = split_map.find(p.partition_id);
        if (it != split_map.end()) {
            // Split skewed partition
            uint32_t num_splits = it->second;
            uint64_t rows_per_split = p.row_count / num_splits;
            for (uint32_t s = 0; s < num_splits; ++s) {
                ExecutionTask task;
                task.task_id = task_id_counter++;
                task.stage_id = stage_id;
                task.source_partitions = {p.partition_id};
                task.estimated_rows = (s == num_splits - 1) ? (p.row_count - rows_per_split * s) : rows_per_split;
                task.is_subpartition = true;
                task.subpartition_index = s;
                task.total_subpartitions = num_splits;
                tasks.push_back(task);
            }
        } else {
            ExecutionTask task;
            task.task_id = task_id_counter++;
            task.stage_id = stage_id;
            task.source_partitions = {p.partition_id};
            task.estimated_rows = p.row_count;
            task.is_subpartition = false;
            task.subpartition_index = 0;
            task.total_subpartitions = 1;
            tasks.push_back(task);
        }
    }

    return tasks;
}

} // namespace optimizer
} // namespace openkl
