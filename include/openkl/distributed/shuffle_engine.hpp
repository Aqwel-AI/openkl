#pragma once

#include "openkl/core/table.hpp"
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include <functional>

namespace openkl {
namespace distributed {

struct ShufflePartition {
    int partition_id;
    std::shared_ptr<Table> data;
    size_t row_count;
    bool is_spilled{false};
    std::string spill_path;
};

class ShuffleBucketManager {
public:
    explicit ShuffleBucketManager(int num_partitions = 4) : num_partitions_(num_partitions) {}
    ~ShuffleBucketManager() = default;

    // Hash partition a table into K shuffle buckets
    std::vector<ShufflePartition> partition_table(const Table& table, const std::string& hash_col);

    int num_partitions() const { return num_partitions_; }

private:
    int num_partitions_{4};
};

struct ExecutionStage {
    int stage_id;
    std::string stage_name;
    std::vector<int> parent_stages;
    std::vector<ShufflePartition> partitions;
    bool failed{false};
};

class LineageGraph {
public:
    LineageGraph() = default;
    ~LineageGraph() = default;

    void add_stage(int stage_id, const std::string& name, const std::vector<int>& parents);
    void set_stage_partitions(int stage_id, const std::vector<ShufflePartition>& parts);

    // Simulate node / worker failure on a partition
    void mark_partition_failed(int stage_id, int partition_id);

    // Recover failed partition from parent stage lineage
    bool recover_partition(int stage_id, int partition_id);

    // Detect data skew and rebalance partitions
    std::vector<ShufflePartition> dynamic_rebalance(int stage_id, double skew_factor = 2.0);

    const ExecutionStage& get_stage(int stage_id) const;

private:
    std::unordered_map<int, ExecutionStage> stages_;
};

} // namespace distributed
} // namespace openkl
