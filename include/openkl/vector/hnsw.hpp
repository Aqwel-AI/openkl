#pragma once

#include "openkl/ndarray.hpp"
#include "openkl/vector/distance.hpp"
#include <memory>
#include <vector>
#include <cstdint>
#include <random>
#include <mutex>

namespace openkl {
namespace vector {

struct HNSWConfig {
    int64_t M = 16;
    int64_t M0 = 32;
    int64_t ef_construction = 64;
    int64_t ef_search = 32;
    DistanceMetric metric = DistanceMetric::Cosine;
    uint32_t random_seed = 42;
};

/**
 * Phase 248: Hierarchical Navigable Small World (HNSW) Graph Index.
 * Multi-layer proximity graph with logarithmic query complexity O(log N)
 * and sub-millisecond Approximate Nearest Neighbor (ANN) search.
 */
class HNSWIndex {
public:
    HNSWIndex(int64_t dim, const HNSWConfig& config = HNSWConfig{});

    void build(const NDArray& vectors);
    int64_t add(const NDArray& vector, int64_t id = -1);
    void add_batch(const NDArray& vectors);

    TopKResult search(
        const NDArray& queries,
        int64_t k,
        int64_t ef = -1,
        const NDArray* filter_mask = nullptr
    ) const;

    int64_t size() const noexcept { return num_nodes_; }
    int64_t dim() const noexcept { return dim_; }
    int64_t max_level() const noexcept { return max_level_; }
    int64_t entry_point() const noexcept { return entry_point_; }
    DistanceMetric metric() const noexcept { return config_.metric; }
    const HNSWConfig& config() const noexcept { return config_; }

private:
    struct Node {
        int64_t id;
        int level;
        std::vector<std::vector<int32_t>> neighbors; // [level + 1][neighbor_idx]
    };

    int random_level();
    float compute_dist(const float* a, const float* b) const;

    std::vector<std::pair<float, int32_t>> search_layer(
        const float* query_ptr,
        const std::vector<int32_t>& enter_points,
        int num_results,
        int layer
    ) const;

    void connect_neighbors(
        int32_t node_idx,
        const std::vector<std::pair<float, int32_t>>& candidates,
        int layer
    );

    int64_t dim_;
    HNSWConfig config_;
    double mL_;
    int64_t num_nodes_ = 0;
    int max_level_ = -1;
    int32_t entry_point_ = -1;

    std::vector<Node> nodes_;
    std::vector<float> vector_data_; // Flattened [num_nodes * dim]
    std::mt19937 rng_;
    mutable std::mutex mutex_;
};

} // namespace vector
} // namespace openkl
