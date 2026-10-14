#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include "openkl/ai/vector_engine.hpp"
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include <cstdint>

namespace openkl {
namespace rag {

enum class HybridFusionMode {
    RRF,               // Reciprocal Rank Fusion
    LinearCombination, // Weighted linear blend of normalized scores
    DenseOnly,         // Dense vector score only
    SparseOnly         // BM25 sparse lexical score only
};

inline std::string fusion_mode_name(HybridFusionMode mode) {
    switch (mode) {
        case HybridFusionMode::RRF:               return "rrf";
        case HybridFusionMode::LinearCombination: return "linear";
        case HybridFusionMode::DenseOnly:         return "dense";
        case HybridFusionMode::SparseOnly:        return "sparse";
    }
    return "unknown";
}

inline HybridFusionMode parse_fusion_mode(const std::string& str) {
    if (str == "rrf" || str == "reciprocal_rank_fusion") return HybridFusionMode::RRF;
    if (str == "linear" || str == "linear_combination" || str == "weighted") return HybridFusionMode::LinearCombination;
    if (str == "dense" || str == "dense_only") return HybridFusionMode::DenseOnly;
    if (str == "sparse" || str == "sparse_only" || str == "bm25") return HybridFusionMode::SparseOnly;
    return HybridFusionMode::RRF;
}

struct BM25Config {
    double k1 = 1.5;
    double b = 0.75;
};

struct HybridSearchConfig {
    HybridFusionMode mode = HybridFusionMode::RRF;
    float alpha = 0.5f;          // Weight for dense score in LinearCombination (1 - alpha for sparse)
    float rrf_k = 60.0f;         // Constant k for Reciprocal Rank Fusion
    size_t candidate_pool = 100; // Size of candidate pool from each modality before fusion
    vector_engine::VectorMetric metric = vector_engine::VectorMetric::Cosine;
};

struct RAGSearchResult {
    uint64_t index = 0;          // Row index in original table
    std::string doc_id;          // Document or chunk ID
    std::string text;            // Document or chunk text
    float dense_score = 0.0f;    // Raw dense vector score
    float sparse_score = 0.0f;   // Raw BM25 lexical score
    float hybrid_score = 0.0f;   // Combined fused score
    uint32_t dense_rank = 0;     // 1-based rank in dense retrieval (0 if unranked)
    uint32_t sparse_rank = 0;    // 1-based rank in sparse retrieval (0 if unranked)
};

// ==============================================================================
// BM25 Sparse Inverted Index
// ==============================================================================
class BM25Index {
public:
    struct Posting {
        uint32_t doc_id;
        uint32_t term_frequency;
    };

    BM25Index(double k1 = 1.5, double b = 0.75);

    void build(const std::vector<std::string>& corpus);
    void build(const Column& text_col);

    std::vector<std::pair<uint64_t, float>> search(const std::string& query,
                                                   size_t top_k,
                                                   const Column* filter_mask = nullptr) const;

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
    std::vector<uint32_t> doc_lengths_;
    std::unordered_map<std::string, std::vector<Posting>> postings_;
    std::unordered_map<std::string, double> idf_cache_;
};

// ==============================================================================
// Hybrid RAG Index (Dense Vectors + BM25 + Relational Metadata)
// ==============================================================================
class HybridRAGIndex {
public:
    HybridRAGIndex();

    void build(std::shared_ptr<Table> table,
               const std::string& vector_col_name,
               const std::string& text_col_name,
               const std::string& id_col_name = "",
               const BM25Config& bm25_cfg = {},
               vector_engine::VectorMetric metric = vector_engine::VectorMetric::Cosine);

    std::vector<RAGSearchResult> search(const std::vector<float>& query_vec,
                                        const std::string& query_text,
                                        size_t top_k = 10,
                                        const HybridSearchConfig& config = {},
                                        const Column* filter_mask = nullptr) const;

    std::vector<RAGSearchResult> search_dense(const std::vector<float>& query_vec,
                                              size_t top_k = 10,
                                              const Column* filter_mask = nullptr) const;

    std::vector<RAGSearchResult> search_sparse(const std::string& query_text,
                                               size_t top_k = 10,
                                               const Column* filter_mask = nullptr) const;

    std::shared_ptr<Table> search_to_table(const std::vector<RAGSearchResult>& results,
                                           const std::vector<std::string>& metadata_cols = {}) const;

    size_t size() const noexcept { return num_records_; }
    size_t dimension() const noexcept { return dim_; }
    const BM25Index& bm25_index() const noexcept { return *bm25_; }
    vector_engine::VectorMetric metric() const noexcept { return metric_; }
    std::shared_ptr<Table> table() const noexcept { return table_; }
    const std::string& vector_column_name() const noexcept { return vector_col_name_; }
    const std::string& text_column_name() const noexcept { return text_col_name_; }
    const std::string& id_column_name() const noexcept { return id_col_name_; }

private:
    std::shared_ptr<Table> table_;
    std::shared_ptr<Column> vector_col_;
    std::shared_ptr<Column> text_col_;
    std::shared_ptr<Column> id_col_;
    std::string vector_col_name_;
    std::string text_col_name_;
    std::string id_col_name_;
    vector_engine::VectorMetric metric_ = vector_engine::VectorMetric::Cosine;
    size_t dim_ = 0;
    size_t num_records_ = 0;
    std::unique_ptr<BM25Index> bm25_;
};

// Fusion Helper Functions
std::vector<RAGSearchResult> fuse_rrf(const std::vector<RAGSearchResult>& dense_results,
                                     const std::vector<RAGSearchResult>& sparse_results,
                                     size_t top_k,
                                     float rrf_k = 60.0f);

std::vector<RAGSearchResult> fuse_linear(const std::vector<RAGSearchResult>& dense_results,
                                        const std::vector<RAGSearchResult>& sparse_results,
                                        size_t top_k,
                                        float alpha = 0.5f);

} // namespace rag
} // namespace openkl
