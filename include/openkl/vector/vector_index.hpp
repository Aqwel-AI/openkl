#pragma once

#include "openkl/ndarray.hpp"
#include "openkl/vector/distance.hpp"
#include "openkl/vector/pq.hpp"
#include "openkl/vector/hnsw.hpp"
#include <memory>
#include <string>
#include <vector>
#include <unordered_set>
#include <cstdint>

namespace openkl {
namespace vector {

enum class IndexAlgorithm {
    Flat,
    IVFFlat,
    IVFPQ,
    HNSW
};

inline std::string index_algorithm_to_string(IndexAlgorithm algo) {
    switch (algo) {
        case IndexAlgorithm::Flat:    return "flat";
        case IndexAlgorithm::IVFFlat: return "ivf_flat";
        case IndexAlgorithm::IVFPQ:   return "ivf_pq";
        case IndexAlgorithm::HNSW:    return "hnsw";
    }
    return "flat";
}

inline IndexAlgorithm parse_index_algorithm(const std::string& name) {
    if (name == "flat" || name == "exact") return IndexAlgorithm::Flat;
    if (name == "ivf_flat" || name == "ivf") return IndexAlgorithm::IVFFlat;
    if (name == "ivf_pq" || name == "pq") return IndexAlgorithm::IVFPQ;
    if (name == "hnsw") return IndexAlgorithm::HNSW;
    return IndexAlgorithm::Flat;
}

struct IndexOptions {
    IndexAlgorithm algorithm = IndexAlgorithm::HNSW;
    DistanceMetric metric = DistanceMetric::Cosine;
    int64_t nlist = 16;             // For IVF
    int64_t nprobe = 4;             // For IVF
    int64_t num_subvectors = 8;     // For IVF-PQ
    int64_t M = 16;                 // For HNSW
    int64_t ef_construction = 64;   // For HNSW
    int64_t ef_search = 32;         // For HNSW
};

/**
 * Phase 250: Unified Vector Search Engine.
 * Supports Flat, IVFFlat, IVFPQ, and HNSW backends with dynamic mutations,
 * metadata filter pushdown, and direct NDArray integration.
 */
class UnifiedVectorIndex {
public:
    UnifiedVectorIndex(int64_t dim, const IndexOptions& options = IndexOptions{});

    void build(const NDArray& vectors);
    int64_t add(const NDArray& vector, int64_t id = -1);
    void add_batch(const NDArray& vectors);
    void remove(int64_t id);

    TopKResult search(
        const NDArray& queries,
        int64_t k,
        const NDArray* filter_mask = nullptr
    ) const;

    int64_t size() const noexcept;
    int64_t dim() const noexcept { return dim_; }
    IndexAlgorithm algorithm() const noexcept { return options_.algorithm; }
    DistanceMetric metric() const noexcept { return options_.metric; }
    const IndexOptions& options() const noexcept { return options_; }

private:
    int64_t dim_;
    IndexOptions options_;
    int64_t num_vectors_ = 0;
    std::vector<int64_t> ids_;

    // Soft deletion set
    std::unordered_set<int64_t> deleted_ids_;

    // Concrete backend implementations
    std::shared_ptr<NDArray> flat_vectors_;
    std::shared_ptr<IVFPQIndex> ivf_pq_;
    std::shared_ptr<HNSWIndex> hnsw_;
};

} // namespace vector
} // namespace openkl
