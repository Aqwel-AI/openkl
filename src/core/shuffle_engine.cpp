#include "openkl/distributed/shuffle_engine.hpp"
#include <algorithm>
#include <numeric>
#include <functional>
#include <stdexcept>
#include <iostream>

namespace openkl {
namespace distributed {

std::vector<ShufflePartition> ShuffleBucketManager::partition_table(const Table& table, const std::string& hash_col) {
    auto col = table.get_column(hash_col);
    if (!col) {
        throw std::invalid_argument("Column '" + hash_col + "' not found for shuffle partitioning");
    }

    size_t n = table.num_rows();
    std::vector<std::vector<uint64_t>> bucket_indices(num_partitions_);

    std::hash<std::string> str_hasher;
    std::hash<int64_t> int_hasher;

    for (size_t i = 0; i < n; ++i) {
        size_t h = 0;
        if (col->type() == DataType::String) {
            h = str_hasher(std::string(col->get_string(i)));
        } else if (col->type() == DataType::Int64) {
            h = int_hasher(col->data<int64_t>()[i]);
        } else if (col->type() == DataType::Int32) {
            h = int_hasher(col->data<int32_t>()[i]);
        } else {
            h = i;
        }

        int bucket = static_cast<int>(h % num_partitions_);
        bucket_indices[bucket].push_back(i);
    }

    std::vector<ShufflePartition> partitions;
    for (int p = 0; p < num_partitions_; ++p) {
        ShufflePartition sp;
        sp.partition_id = p;
        sp.row_count = bucket_indices[p].size();

        if (sp.row_count == 0) {
            sp.data = Table::create({});
        } else {
            std::vector<std::shared_ptr<Column>> p_cols;
            for (size_t c = 0; c < table.num_columns(); ++c) {
                auto src_c = table.get_column(c);
                if (src_c->type() == DataType::Float64) {
                    std::vector<double> v(sp.row_count);
                    const double* src_p = src_c->data<double>();
                    for (size_t k = 0; k < sp.row_count; ++k) v[k] = src_p[bucket_indices[p][k]];
                    p_cols.push_back(Column::from_vector<double>(v, DeviceType::CPU, src_c->name()));
                } else if (src_c->type() == DataType::Float32) {
                    std::vector<float> v(sp.row_count);
                    const float* src_p = src_c->data<float>();
                    for (size_t k = 0; k < sp.row_count; ++k) v[k] = src_p[bucket_indices[p][k]];
                    p_cols.push_back(Column::from_vector<float>(v, DeviceType::CPU, src_c->name()));
                } else if (src_c->type() == DataType::Int32) {
                    std::vector<int32_t> v(sp.row_count);
                    const int32_t* src_p = src_c->data<int32_t>();
                    for (size_t k = 0; k < sp.row_count; ++k) v[k] = src_p[bucket_indices[p][k]];
                    p_cols.push_back(Column::from_vector<int32_t>(v, DeviceType::CPU, src_c->name()));
                } else if (src_c->type() == DataType::Int64) {
                    std::vector<int64_t> v(sp.row_count);
                    const int64_t* src_p = src_c->data<int64_t>();
                    for (size_t k = 0; k < sp.row_count; ++k) v[k] = src_p[bucket_indices[p][k]];
                    p_cols.push_back(Column::from_vector<int64_t>(v, DeviceType::CPU, src_c->name()));
                } else if (src_c->type() == DataType::String) {
                    std::vector<std::string> v(sp.row_count);
                    for (size_t k = 0; k < sp.row_count; ++k) v[k] = std::string(src_c->get_string(bucket_indices[p][k]));
                    p_cols.push_back(Column::from_strings(v, DeviceType::CPU, src_c->name()));
                }
            }
            sp.data = Table::create(p_cols);
        }
        partitions.push_back(sp);
    }

    return partitions;
}

// ==============================================================================
// LineageGraph Implementation
// ==============================================================================

void LineageGraph::add_stage(int stage_id, const std::string& name, const std::vector<int>& parents) {
    ExecutionStage st;
    st.stage_id = stage_id;
    st.stage_name = name;
    st.parent_stages = parents;
    st.failed = false;
    stages_[stage_id] = st;
}

void LineageGraph::set_stage_partitions(int stage_id, const std::vector<ShufflePartition>& parts) {
    stages_[stage_id].partitions = parts;
}

void LineageGraph::mark_partition_failed(int stage_id, int partition_id) {
    auto& st = stages_[stage_id];
    if (partition_id >= 0 && partition_id < static_cast<int>(st.partitions.size())) {
        st.partitions[partition_id].data = nullptr; // Partition lost
        st.partitions[partition_id].row_count = 0;
        st.failed = true;
    }
}

bool LineageGraph::recover_partition(int stage_id, int partition_id) {
    auto it = stages_.find(stage_id);
    if (it == stages_.end()) return false;
    auto& st = it->second;

    if (st.parent_stages.empty()) {
        // Source stage cannot recover without external checkpoint
        return false;
    }

    int parent_id = st.parent_stages[0];
    auto it_p = stages_.find(parent_id);
    if (it_p == stages_.end()) return false;
    const auto& parent_st = it_p->second;

    // Recover from parent partition
    if (partition_id < static_cast<int>(parent_st.partitions.size()) && parent_st.partitions[partition_id].data) {
        st.partitions[partition_id].data = parent_st.partitions[partition_id].data;
        st.partitions[partition_id].row_count = parent_st.partitions[partition_id].row_count;
        st.failed = false;
        return true;
    }
    return false;
}

std::vector<ShufflePartition> LineageGraph::dynamic_rebalance(int stage_id, double skew_factor) {
    auto& st = stages_[stage_id];
    if (st.partitions.empty()) return {};

    size_t total_rows = 0;
    for (const auto& p : st.partitions) total_rows += p.row_count;
    double avg_rows = static_cast<double>(total_rows) / st.partitions.size();

    std::vector<ShufflePartition> rebalanced;
    for (const auto& p : st.partitions) {
        if (p.row_count > skew_factor * avg_rows && p.data && p.data->num_rows() >= 2) {
            // Split skewed partition in half
            size_t mid = p.data->num_rows() / 2;
            std::vector<std::shared_ptr<Column>> c1, c2;
            for (size_t c = 0; c < p.data->num_columns(); ++c) {
                auto col = p.data->get_column(c);
                if (col->type() == DataType::Float64) {
                    const double* ptr = col->data<double>();
                    std::vector<double> v1(ptr, ptr + mid);
                    std::vector<double> v2(ptr + mid, ptr + p.data->num_rows());
                    c1.push_back(Column::from_vector<double>(v1, DeviceType::CPU, col->name()));
                    c2.push_back(Column::from_vector<double>(v2, DeviceType::CPU, col->name()));
                } else if (col->type() == DataType::Int64) {
                    const int64_t* ptr = col->data<int64_t>();
                    std::vector<int64_t> v1(ptr, ptr + mid);
                    std::vector<int64_t> v2(ptr + mid, ptr + p.data->num_rows());
                    c1.push_back(Column::from_vector<int64_t>(v1, DeviceType::CPU, col->name()));
                    c2.push_back(Column::from_vector<int64_t>(v2, DeviceType::CPU, col->name()));
                }
            }
            ShufflePartition sp1{static_cast<int>(rebalanced.size()), Table::create(c1), mid, false, ""};
            ShufflePartition sp2{static_cast<int>(rebalanced.size() + 1), Table::create(c2), p.data->num_rows() - mid, false, ""};
            rebalanced.push_back(sp1);
            rebalanced.push_back(sp2);
        } else {
            ShufflePartition sp = p;
            sp.partition_id = static_cast<int>(rebalanced.size());
            rebalanced.push_back(sp);
        }
    }

    st.partitions = rebalanced;
    return rebalanced;
}

const ExecutionStage& LineageGraph::get_stage(int stage_id) const {
    auto it = stages_.find(stage_id);
    if (it == stages_.end()) {
        throw std::invalid_argument("Stage not found");
    }
    return it->second;
}

} // namespace distributed
} // namespace openkl
