#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include <utility>

namespace openkl {
namespace kernels {

enum class DistanceMetric {
    Cosine,
    DotProduct,
    Euclidean,
    SquaredL2,
    Manhattan
};

DistanceMetric parse_metric(const std::string& name);
std::string metric_to_string(DistanceMetric metric);
bool is_higher_better(DistanceMetric metric);

// Fused SIMD Distance Computations
float dot_product_simd(const float* a, const float* b, size_t dim);
float l2_sq_simd(const float* a, const float* b, size_t dim);
float l1_dist_simd(const float* a, const float* b, size_t dim);
float norm_l2_simd(const float* a, size_t dim);

// Fused single-pass Cosine Similarity: returns dot(u, v) / (||u|| * ||v||)
// Accumulates dot product and norm_sq(v) in a single pass over memory
float cosine_similarity_fused(const float* u, const float* v, size_t dim, float u_norm);

// Pairwise distance between query and single vector
float compute_distance_simd(const float* query, const float* vec, size_t dim, DistanceMetric metric, float query_norm = 0.0f);

// Batch score computation: scores array must have size num_vectors
void compute_batch_distances(
    const float* query,
    const float* vectors,
    size_t num_vectors,
    size_t dim,
    DistanceMetric metric,
    float* out_scores,
    const uint8_t* filter_mask = nullptr
);

// Top-K item: index and score
struct TopKEntry {
    int64_t index;
    float score;

    bool operator>(const TopKEntry& other) const { return score > other.score; }
    bool operator<(const TopKEntry& other) const { return score < other.score; }
};

// Thread-safe high-performance Top-K Selection Heap
std::vector<TopKEntry> select_top_k(
    const float* query,
    const float* vectors,
    size_t num_vectors,
    size_t dim,
    size_t k,
    DistanceMetric metric,
    const uint8_t* filter_mask = nullptr
);

} // namespace kernels
} // namespace openkl
