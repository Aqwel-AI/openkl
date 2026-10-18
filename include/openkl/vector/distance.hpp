#pragma once

#include "openkl/ndarray.hpp"
#include <memory>
#include <string>
#include <vector>
#include <cstdint>

namespace openkl {
namespace vector {

enum class DistanceMetric {
    Cosine,
    DotProduct,
    Euclidean,
    SquaredL2,
    Manhattan
};

inline std::string distance_metric_to_string(DistanceMetric metric) {
    switch (metric) {
        case DistanceMetric::Cosine:     return "cosine";
        case DistanceMetric::DotProduct:  return "dot";
        case DistanceMetric::Euclidean:   return "l2";
        case DistanceMetric::SquaredL2:   return "sq_l2";
        case DistanceMetric::Manhattan:   return "l1";
    }
    return "cosine";
}

inline DistanceMetric parse_distance_metric(const std::string& name) {
    if (name == "cosine" || name == "cos") return DistanceMetric::Cosine;
    if (name == "dot" || name == "dot_product" || name == "ip") return DistanceMetric::DotProduct;
    if (name == "l2" || name == "euclidean") return DistanceMetric::Euclidean;
    if (name == "sq_l2" || name == "squared_l2" || name == "sqeuclidean") return DistanceMetric::SquaredL2;
    if (name == "l1" || name == "manhattan") return DistanceMetric::Manhattan;
    return DistanceMetric::Cosine;
}

struct TopKResult {
    std::shared_ptr<NDArray> indices; // [M, K] Int64
    std::shared_ptr<NDArray> scores;  // [M, K] Float32
};

/**
 * Phase 246: Compute single distance between two 1D vectors u and v.
 */
float compute_vector_distance(
    const NDArray& u,
    const NDArray& v,
    DistanceMetric metric = DistanceMetric::Cosine
);

/**
 * Phase 246: Compute distance between 1D query vector and 2D matrix of vectors [N, D].
 * Returns 1D Float32 NDArray of length N.
 */
std::shared_ptr<NDArray> compute_query_distances(
    const NDArray& query,
    const NDArray& vectors,
    DistanceMetric metric = DistanceMetric::Cosine
);

/**
 * Phase 246: Compute batch pairwise distances between queries [M, D] and vectors [N, D].
 * Returns 2D Float32 NDArray of shape [M, N].
 */
std::shared_ptr<NDArray> compute_pairwise_distances(
    const NDArray& queries,
    const NDArray& vectors,
    DistanceMetric metric = DistanceMetric::Cosine
);

/**
 * Phase 246: High-throughput batch Top-K vector search with optional row filter mask.
 * Returns indices [M, K] and scores [M, K].
 */
TopKResult batch_top_k(
    const NDArray& queries,
    const NDArray& vectors,
    int64_t k,
    DistanceMetric metric = DistanceMetric::Cosine,
    const NDArray* filter_mask = nullptr
);

} // namespace vector
} // namespace openkl
