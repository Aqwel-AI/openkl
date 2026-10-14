#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include <string>
#include <vector>
#include <memory>
#include <cstdint>

namespace openkl {
namespace vector_engine {

enum class VectorMetric {
    Cosine,
    DotProduct,
    L2Distance,
    SquaredL2
};

inline std::string vector_metric_name(VectorMetric m) {
    switch (m) {
        case VectorMetric::Cosine:     return "cosine";
        case VectorMetric::DotProduct:  return "dot";
        case VectorMetric::L2Distance:  return "l2";
        case VectorMetric::SquaredL2:   return "sq_l2";
    }
    return "unknown";
}

inline VectorMetric parse_vector_metric(const std::string& str) {
    if (str == "cosine" || str == "cos") return VectorMetric::Cosine;
    if (str == "dot" || str == "dot_product") return VectorMetric::DotProduct;
    if (str == "l2" || str == "euclidean") return VectorMetric::L2Distance;
    if (str == "sq_l2" || str == "squared_l2") return VectorMetric::SquaredL2;
    return VectorMetric::Cosine;
}

struct VectorSearchResult {
    uint64_t index = 0;
    float score = 0.0f;

    bool operator<(const VectorSearchResult& other) const {
        return score < other.score;
    }
};

/**
 * Compute element-wise Cosine Similarity between a query vector and every vector in vec_col.
 * Returns a Float32 column of similarity scores in [-1.0, 1.0].
 */
std::shared_ptr<Column> cosine_similarity(const Column& vec_col,
                                          const std::vector<float>& query,
                                          DeviceType device = DeviceType::Auto);

/**
 * Compute element-wise Dot Product between a query vector and every vector in vec_col.
 * Returns a Float32 column.
 */
std::shared_ptr<Column> dot_product(const Column& vec_col,
                                    const std::vector<float>& query,
                                    DeviceType device = DeviceType::Auto);

/**
 * Compute element-wise Euclidean (L2) Distance between a query vector and every vector in vec_col.
 * Returns a Float32 column.
 */
std::shared_ptr<Column> l2_distance(const Column& vec_col,
                                    const std::vector<float>& query,
                                    DeviceType device = DeviceType::Auto);

/**
 * Generic vector metric dispatcher.
 */
std::shared_ptr<Column> compute_similarity(const Column& vec_col,
                                           const std::vector<float>& query,
                                           VectorMetric metric,
                                           DeviceType device = DeviceType::Auto);

/**
 * Select the Top-K most similar (or nearest) vectors from vec_col.
 * Optionally pre-filters rows using filter_mask (1 = include, 0 = exclude).
 */
std::vector<VectorSearchResult> top_k(const Column& vec_col,
                                      const std::vector<float>& query,
                                      size_t k,
                                      VectorMetric metric = VectorMetric::Cosine,
                                      const Column* filter_mask = nullptr,
                                      DeviceType device = DeviceType::Auto);

// ==============================================================================
// Vector Index: IVF-Flat & Inverted Indexing
// ==============================================================================
class VectorIndex {
public:
    enum class IndexType {
        Flat,
        IVFFlat,
        HNSW
    };

    VectorIndex(IndexType type = IndexType::IVFFlat, VectorMetric metric = VectorMetric::Cosine);

    void build(const Column& vec_col, size_t nlist = 16);

    std::vector<VectorSearchResult> search(const std::vector<float>& query,
                                          size_t k,
                                          size_t nprobe = 4,
                                          const Column* filter_mask = nullptr) const;

    size_t size() const noexcept { return num_vectors_; }
    size_t dimension() const noexcept { return dim_; }
    IndexType type() const noexcept { return type_; }
    VectorMetric metric() const noexcept { return metric_; }
    size_t nlist() const noexcept { return nlist_; }

private:
    IndexType type_;
    VectorMetric metric_;
    size_t dim_ = 0;
    size_t num_vectors_ = 0;
    std::shared_ptr<Column> indexed_column_;

    // IVF-Flat structures
    size_t nlist_ = 16;
    std::vector<float> centroids_;                         // nlist_ * dim_
    std::vector<std::vector<uint32_t>> inverted_lists_;     // cluster_id -> list of row indices
};

} // namespace vector_engine
} // namespace openkl
