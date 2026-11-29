#include "openkl/vector/hnsw.hpp"
#include <cmath>
#include <algorithm>
#include <queue>
#include <unordered_set>
#include <stdexcept>
#include <cstring>
#include <limits>

namespace openkl {
namespace vector {

namespace {

inline float dot_prod(const float* a, const float* b, int64_t d) {
    float sum = 0.0f;
    for (int64_t i = 0; i < d; ++i) sum += a[i] * b[i];
    return sum;
}

inline float l2_sq(const float* a, const float* b, int64_t d) {
    float sum = 0.0f;
    for (int64_t i = 0; i < d; ++i) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

inline float vec_norm(const float* a, int64_t d) {
    return std::sqrt(dot_prod(a, a, d));
}

} // namespace

HNSWIndex::HNSWIndex(int64_t dim, const HNSWConfig& config)
    : dim_(dim), config_(config), rng_(config.random_seed) {
    if (dim_ <= 0) {
        throw std::invalid_argument("HNSWIndex: dim must be positive");
    }
    if (config_.M <= 1 || config_.M0 <= 1) {
        throw std::invalid_argument("HNSWIndex: M and M0 must be > 1");
    }
    mL_ = 1.0 / std::log(static_cast<double>(config_.M));
}

float HNSWIndex::compute_dist(const float* a, const float* b) const {
    switch (config_.metric) {
        case DistanceMetric::Cosine: {
            float dp = dot_prod(a, b, dim_);
            float na = vec_norm(a, dim_);
            float nb = vec_norm(b, dim_);
            float denom = na * nb;
            if (denom < 1e-12f) return 1.0f;
            float cos_sim = dp / denom;
            cos_sim = std::clamp(cos_sim, -1.0f, 1.0f);
            return 1.0f - cos_sim;
        }
        case DistanceMetric::DotProduct: {
            return -dot_prod(a, b, dim_); // Negate for min-distance convention
        }
        case DistanceMetric::Euclidean: {
            return std::sqrt(l2_sq(a, b, dim_));
        }
        case DistanceMetric::SquaredL2: {
            return l2_sq(a, b, dim_);
        }
        case DistanceMetric::Manhattan: {
            float sum = 0.0f;
            for (int64_t i = 0; i < dim_; ++i) sum += std::abs(a[i] - b[i]);
            return sum;
        }
    }
    return 0.0f;
}

int HNSWIndex::random_level() {
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    double r = dist(rng_);
    if (r == 0.0) r = 0.0000001;
    int lvl = static_cast<int>(-std::log(r) * mL_);
    return lvl;
}

std::vector<std::pair<float, int32_t>> HNSWIndex::search_layer(
    const float* query_ptr,
    const std::vector<int32_t>& enter_points,
    int num_results,
    int layer
) const {
    // min-heap for candidates to explore: lowest dist first
    using DistIdPair = std::pair<float, int32_t>;
    std::priority_queue<DistIdPair, std::vector<DistIdPair>, std::greater<DistIdPair>> candidates;

    // max-heap for nearest neighbors found: highest dist at top so we can prune
    std::priority_queue<DistIdPair> nearest_elements;

    std::unordered_set<int32_t> visited;

    for (int32_t ep : enter_points) {
        float d = compute_dist(query_ptr, vector_data_.data() + ep * dim_);
        visited.insert(ep);
        candidates.emplace(d, ep);
        nearest_elements.emplace(d, ep);
    }

    while (!candidates.empty()) {
        auto curr = candidates.top();
        candidates.pop();

        float curr_dist = curr.first;
        int32_t curr_id = curr.second;

        // If closest candidate is farther than farthest result in nearest_elements, stop
        if (curr_dist > nearest_elements.top().first && static_cast<int>(nearest_elements.size()) >= num_results) {
            break;
        }

        const auto& neighbors = nodes_[curr_id].neighbors[layer];
        for (int32_t neighbor_id : neighbors) {
            if (visited.find(neighbor_id) == visited.end()) {
                visited.insert(neighbor_id);

                float d = compute_dist(query_ptr, vector_data_.data() + neighbor_id * dim_);
                if (static_cast<int>(nearest_elements.size()) < num_results || d < nearest_elements.top().first) {
                    candidates.emplace(d, neighbor_id);
                    nearest_elements.emplace(d, neighbor_id);
                    if (static_cast<int>(nearest_elements.size()) > num_results) {
                        nearest_elements.pop();
                    }
                }
            }
        }
    }

    std::vector<DistIdPair> results;
    results.reserve(nearest_elements.size());
    while (!nearest_elements.empty()) {
        results.push_back(nearest_elements.top());
        nearest_elements.pop();
    }
    std::reverse(results.begin(), results.end()); // ascending order (closest first)
    return results;
}

void HNSWIndex::connect_neighbors(
    int32_t node_idx,
    const std::vector<std::pair<float, int32_t>>& candidates,
    int layer
) {
    int max_conn = (layer == 0) ? static_cast<int>(config_.M0) : static_cast<int>(config_.M);

    auto& neighbors = nodes_[node_idx].neighbors[layer];
    neighbors.clear();
    for (size_t i = 0; i < candidates.size() && static_cast<int>(i) < max_conn; ++i) {
        if (candidates[i].second != node_idx) {
            neighbors.push_back(candidates[i].second);
        }
    }

    // Add reciprocal connections
    for (int32_t neighbor_id : neighbors) {
        auto& nb_list = nodes_[neighbor_id].neighbors[layer];
        if (std::find(nb_list.begin(), nb_list.end(), node_idx) == nb_list.end()) {
            nb_list.push_back(node_idx);
            // Shrink if exceeded
            if (static_cast<int>(nb_list.size()) > max_conn) {
                const float* nb_vec = vector_data_.data() + neighbor_id * dim_;
                std::vector<std::pair<float, int32_t>> scored_nbs;
                scored_nbs.reserve(nb_list.size());
                for (int32_t id : nb_list) {
                    scored_nbs.emplace_back(compute_dist(nb_vec, vector_data_.data() + id * dim_), id);
                }
                std::partial_sort(scored_nbs.begin(), scored_nbs.begin() + max_conn, scored_nbs.end());
                nb_list.clear();
                for (int i = 0; i < max_conn; ++i) {
                    nb_list.push_back(scored_nbs[i].second);
                }
            }
        }
    }
}

int64_t HNSWIndex::add(const NDArray& vector, int64_t id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (int64_t(vector.size()) != dim_) {
        throw std::invalid_argument("HNSWIndex::add: vector length must match index dimension");
    }

    auto v_c = vector.astype(DataType::Float32, false)->ascontiguousarray();
    const float* v_ptr = static_cast<const float*>(v_c->raw_data());

    int32_t node_idx = static_cast<int32_t>(num_nodes_);
    int64_t assigned_id = (id >= 0) ? id : static_cast<int64_t>(node_idx);

    vector_data_.insert(vector_data_.end(), v_ptr, v_ptr + dim_);

    int lvl = random_level();
    Node node;
    node.id = assigned_id;
    node.level = lvl;
    node.neighbors.resize(lvl + 1);
    nodes_.push_back(node);
    num_nodes_++;

    if (node_idx == 0) {
        entry_point_ = node_idx;
        max_level_ = lvl;
        return assigned_id;
    }

    int32_t curr_ep = entry_point_;
    const float* q_ptr = v_ptr;

    // 1. Traverse top levels down to lvl + 1 using greedy 1-NN search
    for (int l = max_level_; l > lvl; --l) {
        auto res = search_layer(q_ptr, {curr_ep}, 1, l);
        if (!res.empty()) {
            curr_ep = res[0].second;
        }
    }

    // 2. Connect in levels min(lvl, max_level) down to 0
    std::vector<int32_t> enter_points = {curr_ep};
    for (int l = std::min(lvl, max_level_); l >= 0; --l) {
        auto candidates = search_layer(q_ptr, enter_points, static_cast<int>(config_.ef_construction), l);
        connect_neighbors(node_idx, candidates, l);
        enter_points.clear();
        for (const auto& c : candidates) {
            enter_points.push_back(c.second);
        }
    }

    if (lvl > max_level_) {
        max_level_ = lvl;
        entry_point_ = node_idx;
    }

    return assigned_id;
}

void HNSWIndex::add_batch(const NDArray& vectors) {
    if (vectors.ndim() != 2 || vectors.shape()[1] != dim_) {
        throw std::invalid_argument("HNSWIndex::add_batch: input must be 2D [N, D]");
    }
    int64_t N = vectors.shape()[0];
    auto v_c = vectors.astype(DataType::Float32, false)->ascontiguousarray();
    const float* ptr = static_cast<const float*>(v_c->raw_data());

    for (int64_t n = 0; n < N; ++n) {
        auto row_arr = NDArray::zeros({dim_}, DataType::Float32);
        std::memcpy(row_arr->raw_data(), ptr + n * dim_, dim_ * sizeof(float));
        add(*row_arr, -1);
    }
}

void HNSWIndex::build(const NDArray& vectors) {
    add_batch(vectors);
}

TopKResult HNSWIndex::search(
    const NDArray& queries,
    int64_t k,
    int64_t ef,
    const NDArray* filter_mask
) const {
    if (queries.ndim() != 2 || queries.shape()[1] != dim_) {
        throw std::invalid_argument("HNSWIndex::search: queries must be 2D [M, D]");
    }
    if (num_nodes_ == 0 || entry_point_ < 0) {
        int64_t M = queries.shape()[0];
        return TopKResult{NDArray::zeros({M, k}, DataType::Int64), NDArray::zeros({M, k}, DataType::Float32)};
    }

    int64_t M = queries.shape()[0];
    int64_t top_k = std::min(k, num_nodes_);
    int search_ef = (ef > 0) ? static_cast<int>(ef) : static_cast<int>(config_.ef_search);
    search_ef = std::max(search_ef, static_cast<int>(top_k));

    auto q_c = queries.astype(DataType::Float32, false)->ascontiguousarray();
    const float* q_ptr = static_cast<const float*>(q_c->raw_data());

    const uint8_t* mask_ptr = nullptr;
    std::shared_ptr<NDArray> mask_c;
    if (filter_mask) {
        mask_c = filter_mask->astype(DataType::UInt8, false)->ascontiguousarray();
        mask_ptr = static_cast<const uint8_t*>(mask_c->raw_data());
    }

    auto out_indices = NDArray::zeros({M, top_k}, DataType::Int64);
    auto out_scores = NDArray::zeros({M, top_k}, DataType::Float32);
    int64_t* idx_ptr = static_cast<int64_t*>(out_indices->raw_data());
    float* sco_ptr = static_cast<float*>(out_scores->raw_data());

    #pragma omp parallel for schedule(dynamic)
    for (int64_t m = 0; m < M; ++m) {
        const float* q_vec = q_ptr + m * dim_;
        int32_t curr_ep = entry_point_;

        // Top layers: greedy 1-NN traversal
        for (int l = max_level_; l > 0; --l) {
            auto res = search_layer(q_vec, {curr_ep}, 1, l);
            if (!res.empty()) {
                curr_ep = res[0].second;
            }
        }

        // Layer 0: search with ef_search
        auto raw_candidates = search_layer(q_vec, {curr_ep}, search_ef, 0);

        std::vector<std::pair<float, int64_t>> filtered;
        filtered.reserve(raw_candidates.size());
        for (const auto& c : raw_candidates) {
            int32_t node_idx = c.second;
            int64_t orig_id = nodes_[node_idx].id;
            if (mask_ptr && mask_ptr[orig_id] == 0) continue;

            float score = c.first;
            // For Cosine and DotProduct, convert back to similarity/positive score
            if (config_.metric == DistanceMetric::Cosine) {
                score = 1.0f - score; // Cosine similarity in [-1, 1]
            } else if (config_.metric == DistanceMetric::DotProduct) {
                score = -score;       // Positive dot product
            }
            filtered.emplace_back(score, orig_id);
        }

        bool higher_is_better = (config_.metric == DistanceMetric::Cosine || config_.metric == DistanceMetric::DotProduct);
        int64_t cur_k = std::min(top_k, static_cast<int64_t>(filtered.size()));

        if (higher_is_better) {
            std::partial_sort(filtered.begin(), filtered.begin() + cur_k, filtered.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
        } else {
            std::partial_sort(filtered.begin(), filtered.begin() + cur_k, filtered.end(),
                              [](const auto& a, const auto& b) { return a.first < b.first; });
        }

        int64_t* m_idx = idx_ptr + m * top_k;
        float* m_sco = sco_ptr + m * top_k;

        for (int64_t i = 0; i < top_k; ++i) {
            if (i < cur_k) {
                m_idx[i] = filtered[i].second;
                m_sco[i] = filtered[i].first;
            } else {
                m_idx[i] = -1;
                m_sco[i] = higher_is_better ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
            }
        }
    }

    return TopKResult{out_indices, out_scores};
}

} // namespace vector
} // namespace openkl
