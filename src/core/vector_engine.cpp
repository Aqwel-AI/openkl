#include "openkl/ai/vector_engine.hpp"
#include "openkl/compute/engine.hpp"
#include <cmath>
#include <queue>
#include <algorithm>
#include <thread>
#include <random>
#include <iostream>

#ifdef OPENKL_ENABLE_METAL
#include "../metal/metal_engine.h"
#endif

#ifdef OPENKL_ENABLE_CUDA
#include "../cuda/cuda_engine.h"
#endif

namespace openkl {
namespace vector_engine {

namespace {

// =============================================================================
// CPU SIMD Unrolled Distance Primitives
// =============================================================================

inline float cpu_dot_product(const float* a, const float* b, size_t dim) {
    float dot0 = 0.0f, dot1 = 0.0f, dot2 = 0.0f, dot3 = 0.0f;
    size_t j = 0;
    for (; j + 3 < dim; j += 4) {
        dot0 += a[j]     * b[j];
        dot1 += a[j + 1] * b[j + 1];
        dot2 += a[j + 2] * b[j + 2];
        dot3 += a[j + 3] * b[j + 3];
    }
    float sum = dot0 + dot1 + dot2 + dot3;
    for (; j < dim; ++j) {
        sum += a[j] * b[j];
    }
    return sum;
}

inline float cpu_l2_sq(const float* a, const float* b, size_t dim) {
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    size_t j = 0;
    for (; j + 3 < dim; j += 4) {
        float diff0 = a[j]     - b[j];
        float diff1 = a[j + 1] - b[j + 1];
        float diff2 = a[j + 2] - b[j + 2];
        float diff3 = a[j + 3] - b[j + 3];
        d0 += diff0 * diff0;
        d1 += diff1 * diff1;
        d2 += diff2 * diff2;
        d3 += diff3 * diff3;
    }
    float sum = d0 + d1 + d2 + d3;
    for (; j < dim; ++j) {
        float diff = a[j] - b[j];
        sum += diff * diff;
    }
    return sum;
}

inline float cpu_vector_norm(const float* a, size_t dim) {
    return std::sqrt(cpu_dot_product(a, a, dim));
}

void cpu_cosine_similarity_parallel(const float* vectors,
                                    const float* query,
                                    float query_norm,
                                    size_t dim,
                                    size_t num_vectors,
                                    float* out_scores) {
    unsigned int num_threads = std::clamp(std::thread::hardware_concurrency(), 1u, 16u);
    if (num_vectors < 500) num_threads = 1;

    std::vector<std::thread> workers;
    size_t chunk_size = (num_vectors + num_threads - 1) / num_threads;

    for (unsigned int t = 0; t < num_threads; ++t) {
        size_t start = t * chunk_size;
        size_t end = std::min(start + chunk_size, num_vectors);
        if (start >= end) break;

        workers.emplace_back([=]() {
            for (size_t i = start; i < end; ++i) {
                const float* vec = vectors + i * dim;
                float dot = cpu_dot_product(vec, query, dim);
                float v_norm = cpu_vector_norm(vec, dim);
                float denom = query_norm * v_norm;
                out_scores[i] = (denom > 1e-12f) ? (dot / denom) : 0.0f;
            }
        });
    }

    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }
}

void cpu_dot_product_parallel(const float* vectors,
                              const float* query,
                              size_t dim,
                              size_t num_vectors,
                              float* out_scores) {
    unsigned int num_threads = std::clamp(std::thread::hardware_concurrency(), 1u, 16u);
    if (num_vectors < 500) num_threads = 1;

    std::vector<std::thread> workers;
    size_t chunk_size = (num_vectors + num_threads - 1) / num_threads;

    for (unsigned int t = 0; t < num_threads; ++t) {
        size_t start = t * chunk_size;
        size_t end = std::min(start + chunk_size, num_vectors);
        if (start >= end) break;

        workers.emplace_back([=]() {
            for (size_t i = start; i < end; ++i) {
                out_scores[i] = cpu_dot_product(vectors + i * dim, query, dim);
            }
        });
    }

    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }
}

void cpu_l2_distance_parallel(const float* vectors,
                              const float* query,
                              size_t dim,
                              size_t num_vectors,
                              float* out_scores) {
    unsigned int num_threads = std::clamp(std::thread::hardware_concurrency(), 1u, 16u);
    if (num_vectors < 500) num_threads = 1;

    std::vector<std::thread> workers;
    size_t chunk_size = (num_vectors + num_threads - 1) / num_threads;

    for (unsigned int t = 0; t < num_threads; ++t) {
        size_t start = t * chunk_size;
        size_t end = std::min(start + chunk_size, num_vectors);
        if (start >= end) break;

        workers.emplace_back([=]() {
            for (size_t i = start; i < end; ++i) {
                out_scores[i] = std::sqrt(cpu_l2_sq(vectors + i * dim, query, dim));
            }
        });
    }

    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }
}

} // anonymous namespace

// =============================================================================
// Compute Kernels: Cosine Similarity, Dot Product, L2 Distance
// =============================================================================

std::shared_ptr<Column> cosine_similarity(const Column& vec_col,
                                          const std::vector<float>& query,
                                          DeviceType device) {
    size_t n = vec_col.size();
    size_t dim = vec_col.dimension();
    if (dim == 0 && n > 0) {
        throw std::runtime_error("Vector column has 0 dimension");
    }
    if (query.size() != dim) {
        throw std::runtime_error("Query dimension mismatch: expected " + std::to_string(dim) +
                                 ", got " + std::to_string(query.size()));
    }

    DeviceType target_device = device;
    if (target_device == DeviceType::Auto) {
#ifdef OPENKL_ENABLE_METAL
        target_device = metal::is_available() ? DeviceType::Metal : DeviceType::CPU;
#elif defined(OPENKL_ENABLE_CUDA)
        target_device = cuda::is_available() ? DeviceType::CUDA : DeviceType::CPU;
#else
        target_device = DeviceType::CPU;
#endif
    }

    auto out_col = Column::create(DataType::Float32, n, target_device, "cosine_similarity");
    if (n == 0) return out_col;

    float query_norm = cpu_vector_norm(query.data(), dim);

#ifdef OPENKL_ENABLE_METAL
    if (target_device == DeviceType::Metal && metal::is_available()) {
        void* h_in = vec_col.buffer() ? vec_col.buffer()->native_handle() : nullptr;
        void* h_out = out_col->buffer() ? out_col->buffer()->native_handle() : nullptr;
        metal::vector_cosine_similarity(vec_col.data<float>(), query.data(), query_norm,
                                        static_cast<uint32_t>(dim), static_cast<uint32_t>(n),
                                        out_col->data<float>(), h_in, h_out);
        return out_col;
    }
#endif

    cpu_cosine_similarity_parallel(vec_col.data<float>(), query.data(), query_norm, dim, n, out_col->data<float>());
    return out_col;
}

std::shared_ptr<Column> dot_product(const Column& vec_col,
                                    const std::vector<float>& query,
                                    DeviceType device) {
    size_t n = vec_col.size();
    size_t dim = vec_col.dimension();
    if (query.size() != dim) {
        throw std::runtime_error("Query dimension mismatch: expected " + std::to_string(dim) +
                                 ", got " + std::to_string(query.size()));
    }

    DeviceType target_device = device;
    if (target_device == DeviceType::Auto) {
#ifdef OPENKL_ENABLE_METAL
        target_device = metal::is_available() ? DeviceType::Metal : DeviceType::CPU;
#elif defined(OPENKL_ENABLE_CUDA)
        target_device = cuda::is_available() ? DeviceType::CUDA : DeviceType::CPU;
#else
        target_device = DeviceType::CPU;
#endif
    }

    auto out_col = Column::create(DataType::Float32, n, target_device, "dot_product");
    if (n == 0) return out_col;

#ifdef OPENKL_ENABLE_METAL
    if (target_device == DeviceType::Metal && metal::is_available()) {
        void* h_in = vec_col.buffer() ? vec_col.buffer()->native_handle() : nullptr;
        void* h_out = out_col->buffer() ? out_col->buffer()->native_handle() : nullptr;
        metal::vector_dot_product(vec_col.data<float>(), query.data(),
                                  static_cast<uint32_t>(dim), static_cast<uint32_t>(n),
                                  out_col->data<float>(), h_in, h_out);
        return out_col;
    }
#endif

    cpu_dot_product_parallel(vec_col.data<float>(), query.data(), dim, n, out_col->data<float>());
    return out_col;
}

std::shared_ptr<Column> l2_distance(const Column& vec_col,
                                    const std::vector<float>& query,
                                    DeviceType device) {
    size_t n = vec_col.size();
    size_t dim = vec_col.dimension();
    if (query.size() != dim) {
        throw std::runtime_error("Query dimension mismatch: expected " + std::to_string(dim) +
                                 ", got " + std::to_string(query.size()));
    }

    DeviceType target_device = device;
    if (target_device == DeviceType::Auto) {
#ifdef OPENKL_ENABLE_METAL
        target_device = metal::is_available() ? DeviceType::Metal : DeviceType::CPU;
#elif defined(OPENKL_ENABLE_CUDA)
        target_device = cuda::is_available() ? DeviceType::CUDA : DeviceType::CPU;
#else
        target_device = DeviceType::CPU;
#endif
    }

    auto out_col = Column::create(DataType::Float32, n, target_device, "l2_distance");
    if (n == 0) return out_col;

#ifdef OPENKL_ENABLE_METAL
    if (target_device == DeviceType::Metal && metal::is_available()) {
        void* h_in = vec_col.buffer() ? vec_col.buffer()->native_handle() : nullptr;
        void* h_out = out_col->buffer() ? out_col->buffer()->native_handle() : nullptr;
        metal::vector_l2_distance(vec_col.data<float>(), query.data(),
                                  static_cast<uint32_t>(dim), static_cast<uint32_t>(n),
                                  out_col->data<float>(), h_in, h_out);
        return out_col;
    }
#endif

    cpu_l2_distance_parallel(vec_col.data<float>(), query.data(), dim, n, out_col->data<float>());
    return out_col;
}

std::shared_ptr<Column> compute_similarity(const Column& vec_col,
                                           const std::vector<float>& query,
                                           VectorMetric metric,
                                           DeviceType device) {
    switch (metric) {
        case VectorMetric::Cosine:
            return cosine_similarity(vec_col, query, device);
        case VectorMetric::DotProduct:
            return dot_product(vec_col, query, device);
        case VectorMetric::L2Distance:
        case VectorMetric::SquaredL2:
            return l2_distance(vec_col, query, device);
    }
    return cosine_similarity(vec_col, query, device);
}

// =============================================================================
// Top-K Selection Operator
// =============================================================================

inline bool is_mask_set(const Column* mask_col, size_t idx) {
    if (!mask_col || !mask_col->buffer()) return true;
    switch (mask_col->type()) {
        case DataType::UInt8:
        case DataType::Bool:
            return mask_col->data<uint8_t>()[idx] != 0;
        case DataType::Int32:
            return mask_col->data<int32_t>()[idx] != 0;
        case DataType::Int64:
            return mask_col->data<int64_t>()[idx] != 0;
        default:
            return true;
    }
}

std::vector<VectorSearchResult> top_k(const Column& vec_col,
                                      const std::vector<float>& query,
                                      size_t k,
                                      VectorMetric metric,
                                      const Column* filter_mask,
                                      DeviceType device) {
    size_t n = vec_col.size();
    if (n == 0 || k == 0) return {};

    auto scores_col = compute_similarity(vec_col, query, metric, device);
    const float* scores = scores_col->data<float>();

    bool is_descending = (metric == VectorMetric::Cosine || metric == VectorMetric::DotProduct);

    if (is_descending) {
        // Find maximum scores: min-heap of size K
        auto comp = [](const VectorSearchResult& a, const VectorSearchResult& b) {
            return a.score > b.score;
        };
        std::priority_queue<VectorSearchResult, std::vector<VectorSearchResult>, decltype(comp)> pq(comp);

        for (size_t i = 0; i < n; ++i) {
            if (filter_mask && !is_mask_set(filter_mask, i)) continue;
            float s = scores[i];
            if (pq.size() < k) {
                pq.push({i, s});
            } else if (s > pq.top().score) {
                pq.pop();
                pq.push({i, s});
            }
        }

        std::vector<VectorSearchResult> res;
        res.reserve(pq.size());
        while (!pq.empty()) {
            res.push_back(pq.top());
            pq.pop();
        }
        std::reverse(res.begin(), res.end());
        return res;
    } else {
        // Find minimum distances: max-heap of size K
        auto comp = [](const VectorSearchResult& a, const VectorSearchResult& b) {
            return a.score < b.score;
        };
        std::priority_queue<VectorSearchResult, std::vector<VectorSearchResult>, decltype(comp)> pq(comp);

        for (size_t i = 0; i < n; ++i) {
            if (filter_mask && !is_mask_set(filter_mask, i)) continue;
            float s = scores[i];
            if (pq.size() < k) {
                pq.push({i, s});
            } else if (s < pq.top().score) {
                pq.pop();
                pq.push({i, s});
            }
        }

        std::vector<VectorSearchResult> res;
        res.reserve(pq.size());
        while (!pq.empty()) {
            res.push_back(pq.top());
            pq.pop();
        }
        std::reverse(res.begin(), res.end());
        return res;
    }
}

// =============================================================================
// Vector Index: IVF-Flat Implementation
// =============================================================================

VectorIndex::VectorIndex(IndexType type, VectorMetric metric)
    : type_(type), metric_(metric) {}

void VectorIndex::build(const Column& vec_col, size_t nlist) {
    indexed_column_ = std::make_shared<Column>(vec_col);
    num_vectors_ = vec_col.size();
    dim_ = vec_col.dimension();
    nlist_ = std::min(nlist, num_vectors_);
    if (nlist_ == 0) nlist_ = 1;

    if (num_vectors_ == 0 || dim_ == 0) return;

    if (type_ == IndexType::Flat) {
        return; // Exact search over indexed_column_
    }

    // Initialize IVF-Flat Centroids using deterministic sampling
    centroids_.resize(nlist_ * dim_);
    inverted_lists_.assign(nlist_, std::vector<uint32_t>());

    const float* raw_vecs = vec_col.data<float>();
    size_t step = std::max(size_t(1), num_vectors_ / nlist_);
    for (size_t c = 0; c < nlist_; ++c) {
        size_t src_idx = std::min(c * step, num_vectors_ - 1);
        std::memcpy(centroids_.data() + c * dim_, raw_vecs + src_idx * dim_, dim_ * sizeof(float));
    }

    // Run 5 K-means refinement iterations
    std::vector<uint32_t> assignments(num_vectors_, 0);
    for (int iter = 0; iter < 5; ++iter) {
        // Assign each vector to closest centroid
        for (size_t i = 0; i < num_vectors_; ++i) {
            const float* v = raw_vecs + i * dim_;
            float best_dist = std::numeric_limits<float>::max();
            uint32_t best_c = 0;
            for (size_t c = 0; c < nlist_; ++c) {
                const float* cent = centroids_.data() + c * dim_;
                float dist = cpu_l2_sq(v, cent, dim_);
                if (dist < best_dist) {
                    best_dist = dist;
                    best_c = static_cast<uint32_t>(c);
                }
            }
            assignments[i] = best_c;
        }

        // Recompute centroids
        std::vector<float> new_centroids(nlist_ * dim_, 0.0f);
        std::vector<size_t> cluster_counts(nlist_, 0);

        for (size_t i = 0; i < num_vectors_; ++i) {
            uint32_t c = assignments[i];
            cluster_counts[c]++;
            const float* v = raw_vecs + i * dim_;
            float* cent = new_centroids.data() + c * dim_;
            for (size_t d = 0; d < dim_; ++d) {
                cent[d] += v[d];
            }
        }

        for (size_t c = 0; c < nlist_; ++c) {
            if (cluster_counts[c] > 0) {
                float inv = 1.0f / static_cast<float>(cluster_counts[c]);
                float* cent = new_centroids.data() + c * dim_;
                for (size_t d = 0; d < dim_; ++d) {
                    cent[d] *= inv;
                }
                std::memcpy(centroids_.data() + c * dim_, cent, dim_ * sizeof(float));
            }
        }
    }

    // Build inverted index lists
    for (size_t i = 0; i < num_vectors_; ++i) {
        inverted_lists_[assignments[i]].push_back(static_cast<uint32_t>(i));
    }
}

std::vector<VectorSearchResult> VectorIndex::search(const std::vector<float>& query,
                                                   size_t k,
                                                   size_t nprobe,
                                                   const Column* filter_mask) const {
    if (!indexed_column_ || num_vectors_ == 0 || k == 0) return {};
    if (query.size() != dim_) {
        throw std::runtime_error("Query dimension mismatch: expected " + std::to_string(dim_) +
                                 ", got " + std::to_string(query.size()));
    }

    if (type_ == IndexType::Flat || nlist_ <= 1) {
        return top_k(*indexed_column_, query, k, metric_, filter_mask);
    }

    // 1. Identify closest nprobe centroids
    nprobe = std::clamp(nprobe, size_t(1), nlist_);
    std::vector<std::pair<float, size_t>> centroid_dists;
    centroid_dists.reserve(nlist_);

    for (size_t c = 0; c < nlist_; ++c) {
        const float* cent = centroids_.data() + c * dim_;
        float d = cpu_l2_sq(query.data(), cent, dim_);
        centroid_dists.emplace_back(d, c);
    }
    std::partial_sort(centroid_dists.begin(), centroid_dists.begin() + nprobe, centroid_dists.end());

    // 2. Scan inverted lists for the selected centroids
    const float* raw_vecs = indexed_column_->data<float>();
    float q_norm = (metric_ == VectorMetric::Cosine) ? cpu_vector_norm(query.data(), dim_) : 1.0f;
    bool is_descending = (metric_ == VectorMetric::Cosine || metric_ == VectorMetric::DotProduct);

    std::vector<VectorSearchResult> candidates;
    for (size_t p = 0; p < nprobe; ++p) {
        size_t c = centroid_dists[p].second;
        for (uint32_t idx : inverted_lists_[c]) {
            if (filter_mask && !is_mask_set(filter_mask, idx)) continue;
            const float* v = raw_vecs + idx * dim_;
            float score = 0.0f;
            if (metric_ == VectorMetric::Cosine) {
                float dot = cpu_dot_product(v, query.data(), dim_);
                float v_norm = cpu_vector_norm(v, dim_);
                float denom = q_norm * v_norm;
                score = (denom > 1e-12f) ? (dot / denom) : 0.0f;
            } else if (metric_ == VectorMetric::DotProduct) {
                score = cpu_dot_product(v, query.data(), dim_);
            } else if (metric_ == VectorMetric::L2Distance) {
                score = std::sqrt(cpu_l2_sq(v, query.data(), dim_));
            } else {
                score = cpu_l2_sq(v, query.data(), dim_);
            }
            candidates.push_back({idx, score});
        }
    }

    if (candidates.empty()) return {};

    size_t top_count = std::min(k, candidates.size());
    if (is_descending) {
        std::partial_sort(candidates.begin(), candidates.begin() + top_count, candidates.end(),
                          [](const VectorSearchResult& a, const VectorSearchResult& b) {
                              return a.score > b.score;
                          });
    } else {
        std::partial_sort(candidates.begin(), candidates.begin() + top_count, candidates.end(),
                          [](const VectorSearchResult& a, const VectorSearchResult& b) {
                              return a.score < b.score;
                          });
    }
    candidates.resize(top_count);
    return candidates;
}

} // namespace vector_engine
} // namespace openkl
