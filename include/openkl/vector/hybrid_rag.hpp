#pragma once

#include "openkl/ndarray.hpp"
#include "openkl/vector/distance.hpp"
#include "openkl/vector/hnsw.hpp"
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include <cstdint>

namespace openkl {
namespace vector {

enum class VectorFusionMode {
    RRF,               // Reciprocal Rank Fusion
    LinearCombination, // Convex score combination alpha * dense + (1 - alpha) * sparse
    DenseOnly,         // Dense vector search only
    SparseOnly         // BM25 sparse lexical search only
};

inline std::string vector_fusion_mode_to_string(VectorFusionMode mode) {
    switch (mode) {
        case VectorFusionMode::RRF:               return "rrf";
        case VectorFusionMode::LinearCombination: return "linear";
        case VectorFusionMode::DenseOnly:         return "dense";
        case VectorFusionMode::SparseOnly:        return "sparse";
    }
    return "rrf";
}

inline VectorFusionMode parse_vector_fusion_mode(const std::string& str) {
    if (str == "rrf" || str == "reciprocal_rank_fusion") return VectorFusionMode::RRF;
    if (str == "linear" || str == "linear_combination" || str == "weighted") return VectorFusionMode::LinearCombination;
    if (str == "dense" || str == "dense_only") return VectorFusionMode::DenseOnly;
    if (str == "sparse" || str == "sparse_only" || str == "bm25") return VectorFusionMode::SparseOnly;
    return VectorFusionMode::RRF;
}

struct HybridRAGHit {
    int64_t doc_id = 0;
    std::string text;
    float dense_score = 0.0f;
    float sparse_score = 0.0f;
    float fused_score = 0.0f;
    int32_t dense_rank = 0;   // 1-based rank (0 if unranked)
    int32_t sparse_rank = 0;  // 1-based rank (0 if unranked)
};

struct HybridRAGConfig {
    double bm25_k1 = 1.5;
    double bm25_b = 0.75;
    VectorFusionMode mode = VectorFusionMode::RRF;
    float alpha = 0.5f;          // Weight for dense in LinearCombination
    float rrf_k = 60.0f;         // Smoothing constant for RRF
    int64_t candidate_pool = 64; // Candidates per modality before fusion
    DistanceMetric metric = DistanceMetric::Cosine;
};

/**
 * Phase 249: BM25 Sparse Lexical Inverted Index.
 */
class BM25LexicalIndex {
public:
    struct Posting {
        int64_t doc_id;
        uint32_t term_frequency;
    };

    BM25LexicalIndex(double k1 = 1.5, double b = 0.75);

    void build(const std::vector<std::string>& corpus);
    void add_document(int64_t doc_id, const std::string& text);

    std::vector<std::pair<int64_t, float>> search(
        const std::string& query,
        int64_t top_k,
        const std::vector<bool>* filter_mask = nullptr
    ) const;

    size_t num_documents() const noexcept { return num_docs_; }
    double avg_doc_len() const noexcept { return avg_doc_len_; }
    size_t vocab_size() const noexcept { return postings_.size(); }
    double k1() const noexcept { return k1_; }
    double b() const noexcept { return b_; }

    static std::vector<std::string> tokenize(const std::string& text);

private:
    double k1_;
    double b_;
    size_t num_docs_ = 0;
    double avg_doc_len_ = 0.0;
    std::unordered_map<int64_t, uint32_t> doc_lengths_;
    std::unordered_map<std::string, std::vector<Posting>> postings_;
    std::unordered_map<std::string, double> idf_cache_;
};

/**
 * Phase 249: Hybrid Dense-Sparse RAG Search Engine.
 * Integrates HNSW dense semantic similarity with BM25 sparse keyword search,
 * executing rank fusion or score combination to eliminate hallucinations and recall misses.
 */
class HybridRAGIndex {
public:
    HybridRAGIndex(int64_t dim, const HybridRAGConfig& config = HybridRAGConfig{});

    void build(const std::vector<std::string>& documents, const NDArray& vectors);
    void add(int64_t doc_id, const std::string& text, const NDArray& vector);

    std::vector<HybridRAGHit> search(
        const std::string& query_text,
        const NDArray& query_vector,
        int64_t k,
        VectorFusionMode mode = VectorFusionMode::RRF,
        float alpha = 0.5f,
        float rrf_k = 60.0f,
        int64_t candidate_pool = 64,
        const NDArray* filter_mask = nullptr
    ) const;

    int64_t size() const noexcept { return num_docs_; }
    int64_t dim() const noexcept { return dim_; }
    const HybridRAGConfig& config() const noexcept { return config_; }

private:
    int64_t dim_;
    HybridRAGConfig config_;
    int64_t num_docs_ = 0;

    std::unordered_map<int64_t, std::string> documents_;
    std::shared_ptr<BM25LexicalIndex> bm25_;
    std::shared_ptr<HNSWIndex> hnsw_;
};

} // namespace vector
} // namespace openkl
