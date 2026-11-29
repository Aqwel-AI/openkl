#include "openkl/vector/distance.hpp"
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <limits>
#include <queue>

namespace openkl {
namespace vector {

namespace {

inline float dot_prod(const float* a, const float* b, int64_t d) {
    float sum = 0.0f;
    int64_t i = 0;
    // 4-way unroll
    for (; i + 3 < d; i += 4) {
        sum += a[i] * b[i] + a[i + 1] * b[i + 1] + a[i + 2] * b[i + 2] + a[i + 3] * b[i + 3];
    }
    for (; i < d; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline float l2_sq(const float* a, const float* b, int64_t d) {
    float sum = 0.0f;
    int64_t i = 0;
    for (; i + 3 < d; i += 4) {
        float d0 = a[i] - b[i];
        float d1 = a[i + 1] - b[i + 1];
        float d2 = a[i + 2] - b[i + 2];
        float d3 = a[i + 3] - b[i + 3];
        sum += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
    }
    for (; i < d; ++i) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

inline float l1_dist(const float* a, const float* b, int64_t d) {
    float sum = 0.0f;
    for (int64_t i = 0; i < d; ++i) {
        sum += std::abs(a[i] - b[i]);
    }
    return sum;
}

inline float vec_norm(const float* a, int64_t d) {
    return std::sqrt(dot_prod(a, a, d));
}

inline float calc_dist(const float* u, const float* v, int64_t d, DistanceMetric metric) {
    switch (metric) {
        case DistanceMetric::Cosine: {
            float dp = dot_prod(u, v, d);
            float nu = vec_norm(u, d);
            float nv = vec_norm(v, d);
            float denom = nu * nv;
            if (denom < 1e-12f) return 1.0f;
            float cos_sim = dp / denom;
            cos_sim = std::clamp(cos_sim, -1.0f, 1.0f);
            return 1.0f - cos_sim;
        }
        case DistanceMetric::DotProduct: {
            return dot_prod(u, v, d);
        }
        case DistanceMetric::Euclidean: {
            return std::sqrt(l2_sq(u, v, d));
        }
        case DistanceMetric::SquaredL2: {
            return l2_sq(u, v, d);
        }
        case DistanceMetric::Manhattan: {
            return l1_dist(u, v, d);
        }
    }
    return 0.0f;
}

} // namespace

float compute_vector_distance(
    const NDArray& u,
    const NDArray& v,
    DistanceMetric metric
) {
    if (u.size() != v.size()) {
        throw std::invalid_argument("compute_vector_distance: vectors must have identical dimensions");
    }
    auto u_c = u.astype(DataType::Float32, false)->ascontiguousarray();
    auto v_c = v.astype(DataType::Float32, false)->ascontiguousarray();

    const float* u_ptr = static_cast<const float*>(u_c->raw_data());
    const float* v_ptr = static_cast<const float*>(v_c->raw_data());
    return calc_dist(u_ptr, v_ptr, u.size(), metric);
}

std::shared_ptr<NDArray> compute_query_distances(
    const NDArray& query,
    const NDArray& vectors,
    DistanceMetric metric
) {
    if (vectors.ndim() != 2) {
        throw std::invalid_argument("compute_query_distances: vectors must be 2D [N, D]");
    }
    int64_t N = vectors.shape()[0];
    int64_t D = vectors.shape()[1];
    if (int64_t(query.size()) != D) {
        throw std::invalid_argument("compute_query_distances: query length must match vector dimension D");
    }

    auto q_c = query.astype(DataType::Float32, false)->ascontiguousarray();
    auto v_c = vectors.astype(DataType::Float32, false)->ascontiguousarray();

    const float* q_ptr = static_cast<const float*>(q_c->raw_data());
    const float* v_ptr = static_cast<const float*>(v_c->raw_data());

    auto out = NDArray::zeros({N}, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());

    #pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < N; ++i) {
        out_ptr[i] = calc_dist(q_ptr, v_ptr + i * D, D, metric);
    }

    return out;
}

std::shared_ptr<NDArray> compute_pairwise_distances(
    const NDArray& queries,
    const NDArray& vectors,
    DistanceMetric metric
) {
    if (queries.ndim() != 2 || vectors.ndim() != 2) {
        throw std::invalid_argument("compute_pairwise_distances: queries and vectors must be 2D [M, D] and [N, D]");
    }
    int64_t M = queries.shape()[0];
    int64_t D = queries.shape()[1];
    int64_t N = vectors.shape()[0];
    if (vectors.shape()[1] != D) {
        throw std::invalid_argument("compute_pairwise_distances: dimension mismatch between queries and vectors");
    }

    auto q_c = queries.astype(DataType::Float32, false)->ascontiguousarray();
    auto v_c = vectors.astype(DataType::Float32, false)->ascontiguousarray();

    const float* q_ptr = static_cast<const float*>(q_c->raw_data());
    const float* v_ptr = static_cast<const float*>(v_c->raw_data());

    auto out = NDArray::zeros({M, N}, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());

    #pragma omp parallel for schedule(dynamic)
    for (int64_t m = 0; m < M; ++m) {
        const float* q_vec = q_ptr + m * D;
        float* o_row = out_ptr + m * N;
        for (int64_t n = 0; n < N; ++n) {
            o_row[n] = calc_dist(q_vec, v_ptr + n * D, D, metric);
        }
    }

    return out;
}

TopKResult batch_top_k(
    const NDArray& queries,
    const NDArray& vectors,
    int64_t k,
    DistanceMetric metric,
    const NDArray* filter_mask
) {
    if (queries.ndim() != 2 || vectors.ndim() != 2) {
        throw std::invalid_argument("batch_top_k: queries and vectors must be 2D");
    }
    int64_t M = queries.shape()[0];
    int64_t D = queries.shape()[1];
    int64_t N = vectors.shape()[0];
    if (vectors.shape()[1] != D) {
        throw std::invalid_argument("batch_top_k: dimension mismatch");
    }
    if (k <= 0) {
        throw std::invalid_argument("batch_top_k: k must be positive");
    }

    int64_t top_k = std::min(k, N);

    auto q_c = queries.astype(DataType::Float32, false)->ascontiguousarray();
    auto v_c = vectors.astype(DataType::Float32, false)->ascontiguousarray();
    const float* q_ptr = static_cast<const float*>(q_c->raw_data());
    const float* v_ptr = static_cast<const float*>(v_c->raw_data());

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

    // Higher is better for DotProduct and Cosine Similarity
    bool higher_is_better = (metric == DistanceMetric::DotProduct || metric == DistanceMetric::Cosine);

    #pragma omp parallel for schedule(dynamic)
    for (int64_t m = 0; m < M; ++m) {
        const float* q_vec = q_ptr + m * D;
        float q_n = (metric == DistanceMetric::Cosine) ? vec_norm(q_vec, D) : 1.0f;

        std::vector<std::pair<float, int64_t>> candidates;
        candidates.reserve(N);

        for (int64_t n = 0; n < N; ++n) {
            if (mask_ptr && mask_ptr[n] == 0) continue;

            const float* v_vec = v_ptr + n * D;
            float score = 0.0f;
            if (metric == DistanceMetric::Cosine) {
                float dp = dot_prod(q_vec, v_vec, D);
                float vn = vec_norm(v_vec, D);
                float denom = q_n * vn;
                score = (denom > 1e-12f) ? (dp / denom) : 0.0f;
            } else if (metric == DistanceMetric::DotProduct) {
                score = dot_prod(q_vec, v_vec, D);
            } else if (metric == DistanceMetric::Euclidean) {
                score = std::sqrt(l2_sq(q_vec, v_vec, D));
            } else if (metric == DistanceMetric::SquaredL2) {
                score = l2_sq(q_vec, v_vec, D);
            } else {
                score = l1_dist(q_vec, v_vec, D);
            }
            candidates.emplace_back(score, n);
        }

        int64_t cur_k = std::min(top_k, static_cast<int64_t>(candidates.size()));
        if (higher_is_better) {
            std::partial_sort(candidates.begin(), candidates.begin() + cur_k, candidates.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
        } else {
            std::partial_sort(candidates.begin(), candidates.begin() + cur_k, candidates.end(),
                              [](const auto& a, const auto& b) { return a.first < b.first; });
        }

        int64_t* m_idx = idx_ptr + m * top_k;
        float* m_sco = sco_ptr + m * top_k;

        for (int64_t i = 0; i < top_k; ++i) {
            if (i < cur_k) {
                m_idx[i] = candidates[i].second;
                m_sco[i] = candidates[i].first;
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
