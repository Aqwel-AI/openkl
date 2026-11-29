#include "openkl/ai/rag_engine.hpp"
#include "openkl/ai/vector_engine.hpp"
#include <cmath>
#include <algorithm>
#include <unordered_set>
#include <cctype>
#include <stdexcept>
#include <iostream>

namespace openkl {
namespace rag {

// ==============================================================================
// BM25Index Implementation
// ==============================================================================

BM25Index::BM25Index(double k1, double b)
    : k1_(k1), b_(b) {}

std::vector<std::string> BM25Index::tokenize(const std::string& text) {
    std::vector<std::string> tokens;
    std::string current;
    current.reserve(32);
    for (char c : text) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            current.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
        } else if (!current.empty()) {
            tokens.push_back(std::move(current));
            current.clear();
        }
    }
    if (!current.empty()) {
        tokens.push_back(std::move(current));
    }
    return tokens;
}

void BM25Index::build(const std::vector<std::string>& corpus) {
    postings_.clear();
    idf_cache_.clear();
    doc_lengths_.clear();
    num_docs_ = corpus.size();
    if (num_docs_ == 0) {
        avg_doc_len_ = 0.0;
        return;
    }

    doc_lengths_.resize(num_docs_, 0);
    uint64_t total_tokens = 0;

    for (size_t doc_id = 0; doc_id < num_docs_; ++doc_id) {
        std::vector<std::string> tokens = tokenize(corpus[doc_id]);
        doc_lengths_[doc_id] = static_cast<uint32_t>(tokens.size());
        total_tokens += tokens.size();

        std::unordered_map<std::string, uint32_t> term_counts;
        for (const auto& token : tokens) {
            term_counts[token]++;
        }

        for (const auto& [term, count] : term_counts) {
            postings_[term].push_back(Posting{static_cast<uint32_t>(doc_id), count});
        }
    }

    avg_doc_len_ = static_cast<double>(total_tokens) / static_cast<double>(num_docs_);

    // Compute Robertson-Spärck Jones IDF with smoothing
    for (const auto& [term, posting_list] : postings_) {
        double df = static_cast<double>(posting_list.size());
        // IDF(t) = ln((N - DF + 0.5) / (DF + 0.5) + 1.0)
        double idf = std::log((static_cast<double>(num_docs_) - df + 0.5) / (df + 0.5) + 1.0);
        if (idf < 0.0) idf = 0.0;
        idf_cache_[term] = idf;
    }
}

void BM25Index::build(const Column& text_col) {
    std::vector<std::string> corpus;
    corpus.reserve(text_col.size());
    for (size_t i = 0; i < text_col.size(); ++i) {
        corpus.emplace_back(text_col.get_string(i));
    }
    build(corpus);
}

std::vector<std::pair<uint64_t, float>> BM25Index::search(const std::string& query,
                                                          size_t top_k,
                                                          const Column* filter_mask) const {
    if (num_docs_ == 0 || top_k == 0) return {};

    std::vector<std::string> query_tokens = tokenize(query);
    if (query_tokens.empty()) return {};

    std::unordered_map<uint32_t, float> doc_scores;
    const uint8_t* mask_data = (filter_mask && filter_mask->buffer()) ? filter_mask->data<uint8_t>() : nullptr;

    double avgdl = (avg_doc_len_ > 0.0) ? avg_doc_len_ : 1.0;

    for (const auto& token : query_tokens) {
        auto idf_it = idf_cache_.find(token);
        if (idf_it == idf_cache_.end()) continue;
        double idf = idf_it->second;

        auto post_it = postings_.find(token);
        if (post_it == postings_.end()) continue;

        for (const auto& p : post_it->second) {
            uint32_t doc_id = p.doc_id;
            if (mask_data && mask_data[doc_id] == 0) continue;

            double tf = static_cast<double>(p.term_frequency);
            double doc_len = static_cast<double>(doc_lengths_[doc_id]);
            double denom = tf + k1_ * (1.0 - b_ + b_ * (doc_len / avgdl));
            double score = idf * ((tf * (k1_ + 1.0)) / (denom > 0.0 ? denom : 1.0));

            doc_scores[doc_id] += static_cast<float>(score);
        }
    }

    std::vector<std::pair<uint64_t, float>> results;
    results.reserve(doc_scores.size());
    for (const auto& [doc_id, score] : doc_scores) {
        results.emplace_back(doc_id, score);
    }

    std::sort(results.begin(), results.end(), [](const auto& a, const auto& b) {
        return a.second > b.second;
    });

    if (results.size() > top_k) {
        results.resize(top_k);
    }

    return results;
}

// ==============================================================================
// HybridRAGIndex Implementation
// ==============================================================================

HybridRAGIndex::HybridRAGIndex()
    : bm25_(std::make_unique<BM25Index>()) {}

void HybridRAGIndex::build(std::shared_ptr<Table> table,
                           const std::string& vector_col_name,
                           const std::string& text_col_name,
                           const std::string& id_col_name,
                           const BM25Config& bm25_cfg,
                           vector_engine::VectorMetric metric) {
    if (!table) {
        throw std::invalid_argument("HybridRAGIndex::build: table cannot be null");
    }

    table_ = table;
    vector_col_name_ = vector_col_name;
    text_col_name_ = text_col_name;
    id_col_name_ = id_col_name;
    metric_ = metric;

    vector_col_ = table->get_column(vector_col_name);
    if (!vector_col_ || vector_col_->type() != DataType::Vector) {
        throw std::invalid_argument("HybridRAGIndex::build: column '" + vector_col_name + "' must be a DataType::Vector column");
    }

    text_col_ = table->get_column(text_col_name);
    if (!text_col_ || (text_col_->type() != DataType::String && text_col_->type() != DataType::Categorical)) {
        throw std::invalid_argument("HybridRAGIndex::build: column '" + text_col_name + "' must be a String or Categorical column");
    }

    if (!id_col_name.empty()) {
        id_col_ = table->get_column(id_col_name);
    }

    dim_ = vector_col_->dimension();
    num_records_ = table->num_rows();

    bm25_ = std::make_unique<BM25Index>(bm25_cfg.k1, bm25_cfg.b);
    bm25_->build(*text_col_);
}

std::vector<RAGSearchResult> HybridRAGIndex::search_dense(const std::vector<float>& query_vec,
                                                          size_t top_k,
                                                          const Column* filter_mask) const {
    if (!vector_col_ || num_records_ == 0 || top_k == 0) return {};

    auto hits = vector_engine::top_k(*vector_col_, query_vec, top_k, metric_, filter_mask);
    std::vector<RAGSearchResult> results;
    results.reserve(hits.size());

    for (size_t i = 0; i < hits.size(); ++i) {
        RAGSearchResult res;
        res.index = hits[i].index;
        res.dense_score = hits[i].score;
        res.sparse_score = 0.0f;
        res.hybrid_score = hits[i].score;
        res.dense_rank = static_cast<uint32_t>(i + 1);
        res.sparse_rank = 0;

        if (id_col_) {
            if (id_col_->type() == DataType::String || id_col_->type() == DataType::Categorical) {
                res.doc_id = std::string(id_col_->get_string(res.index));
            } else if (id_col_->type() == DataType::Int64) {
                res.doc_id = std::to_string(id_col_->data<int64_t>()[res.index]);
            } else if (id_col_->type() == DataType::Int32) {
                res.doc_id = std::to_string(id_col_->data<int32_t>()[res.index]);
            } else {
                res.doc_id = std::to_string(res.index);
            }
        } else {
            res.doc_id = std::to_string(res.index);
        }

        res.text = std::string(text_col_->get_string(res.index));
        results.push_back(std::move(res));
    }

    return results;
}

std::vector<RAGSearchResult> HybridRAGIndex::search_sparse(const std::string& query_text,
                                                           size_t top_k,
                                                           const Column* filter_mask) const {
    if (!bm25_ || num_records_ == 0 || top_k == 0) return {};

    auto hits = bm25_->search(query_text, top_k, filter_mask);
    std::vector<RAGSearchResult> results;
    results.reserve(hits.size());

    for (size_t i = 0; i < hits.size(); ++i) {
        RAGSearchResult res;
        res.index = hits[i].first;
        res.dense_score = 0.0f;
        res.sparse_score = hits[i].second;
        res.hybrid_score = hits[i].second;
        res.dense_rank = 0;
        res.sparse_rank = static_cast<uint32_t>(i + 1);

        if (id_col_) {
            if (id_col_->type() == DataType::String || id_col_->type() == DataType::Categorical) {
                res.doc_id = std::string(id_col_->get_string(res.index));
            } else if (id_col_->type() == DataType::Int64) {
                res.doc_id = std::to_string(id_col_->data<int64_t>()[res.index]);
            } else if (id_col_->type() == DataType::Int32) {
                res.doc_id = std::to_string(id_col_->data<int32_t>()[res.index]);
            } else {
                res.doc_id = std::to_string(res.index);
            }
        } else {
            res.doc_id = std::to_string(res.index);
        }

        res.text = std::string(text_col_->get_string(res.index));
        results.push_back(std::move(res));
    }

    return results;
}

std::vector<RAGSearchResult> HybridRAGIndex::search(const std::vector<float>& query_vec,
                                                    const std::string& query_text,
                                                    size_t top_k,
                                                    const HybridSearchConfig& config,
                                                    const Column* filter_mask) const {
    if (top_k == 0 || num_records_ == 0) return {};

    if (config.mode == HybridFusionMode::DenseOnly) {
        return search_dense(query_vec, top_k, filter_mask);
    }
    if (config.mode == HybridFusionMode::SparseOnly) {
        return search_sparse(query_text, top_k, filter_mask);
    }

    size_t pool_size = std::max(top_k * 3, config.candidate_pool);
    auto dense_candidates = search_dense(query_vec, pool_size, filter_mask);
    auto sparse_candidates = search_sparse(query_text, pool_size, filter_mask);

    if (config.mode == HybridFusionMode::RRF) {
        return fuse_rrf(dense_candidates, sparse_candidates, top_k, config.rrf_k);
    } else {
        return fuse_linear(dense_candidates, sparse_candidates, top_k, config.alpha);
    }
}

// ==============================================================================
// Fusion Functions
// ==============================================================================

std::vector<RAGSearchResult> fuse_rrf(const std::vector<RAGSearchResult>& dense_results,
                                     const std::vector<RAGSearchResult>& sparse_results,
                                     size_t top_k,
                                     float rrf_k) {
    std::unordered_map<uint64_t, RAGSearchResult> merged;

    for (const auto& item : dense_results) {
        auto& entry = merged[item.index];
        entry.index = item.index;
        entry.doc_id = item.doc_id;
        entry.text = item.text;
        entry.dense_score = item.dense_score;
        entry.dense_rank = item.dense_rank;
    }

    for (const auto& item : sparse_results) {
        auto& entry = merged[item.index];
        entry.index = item.index;
        entry.doc_id = item.doc_id;
        entry.text = item.text;
        entry.sparse_score = item.sparse_score;
        entry.sparse_rank = item.sparse_rank;
    }

    std::vector<RAGSearchResult> fused;
    fused.reserve(merged.size());

    for (auto& [idx, res] : merged) {
        float rrf = 0.0f;
        if (res.dense_rank > 0) {
            rrf += 1.0f / (rrf_k + static_cast<float>(res.dense_rank));
        }
        if (res.sparse_rank > 0) {
            rrf += 1.0f / (rrf_k + static_cast<float>(res.sparse_rank));
        }
        res.hybrid_score = rrf;
        fused.push_back(res);
    }

    std::sort(fused.begin(), fused.end(), [](const auto& a, const auto& b) {
        return a.hybrid_score > b.hybrid_score;
    });

    if (fused.size() > top_k) {
        fused.resize(top_k);
    }

    return fused;
}

std::vector<RAGSearchResult> fuse_linear(const std::vector<RAGSearchResult>& dense_results,
                                        const std::vector<RAGSearchResult>& sparse_results,
                                        size_t top_k,
                                        float alpha) {
    std::unordered_map<uint64_t, RAGSearchResult> merged;

    float min_dense = 1e9f, max_dense = -1e9f;
    for (const auto& item : dense_results) {
        if (item.dense_score < min_dense) min_dense = item.dense_score;
        if (item.dense_score > max_dense) max_dense = item.dense_score;
        auto& entry = merged[item.index];
        entry.index = item.index;
        entry.doc_id = item.doc_id;
        entry.text = item.text;
        entry.dense_score = item.dense_score;
        entry.dense_rank = item.dense_rank;
    }

    float min_sparse = 1e9f, max_sparse = -1e9f;
    for (const auto& item : sparse_results) {
        if (item.sparse_score < min_sparse) min_sparse = item.sparse_score;
        if (item.sparse_score > max_sparse) max_sparse = item.sparse_score;
        auto& entry = merged[item.index];
        entry.index = item.index;
        entry.doc_id = item.doc_id;
        entry.text = item.text;
        entry.sparse_score = item.sparse_score;
        entry.sparse_rank = item.sparse_rank;
    }

    float dense_range = (max_dense > min_dense) ? (max_dense - min_dense) : 1.0f;
    float sparse_range = (max_sparse > min_sparse) ? (max_sparse - min_sparse) : 1.0f;

    std::vector<RAGSearchResult> fused;
    fused.reserve(merged.size());

    for (auto& [idx, res] : merged) {
        float norm_dense = (res.dense_rank > 0) ? ((res.dense_score - min_dense) / dense_range) : 0.0f;
        float norm_sparse = (res.sparse_rank > 0) ? ((res.sparse_score - min_sparse) / sparse_range) : 0.0f;

        res.hybrid_score = alpha * norm_dense + (1.0f - alpha) * norm_sparse;
        fused.push_back(res);
    }

    std::sort(fused.begin(), fused.end(), [](const auto& a, const auto& b) {
        return a.hybrid_score > b.hybrid_score;
    });

    if (fused.size() > top_k) {
        fused.resize(top_k);
    }

    return fused;
}

std::shared_ptr<Table> HybridRAGIndex::search_to_table(const std::vector<RAGSearchResult>& results,
                                                       const std::vector<std::string>& metadata_cols) const {
    size_t n = results.size();
    if (n == 0) {
        return Table::create({});
    }

    std::vector<int64_t> indices(n);
    std::vector<std::string> ids(n);
    std::vector<std::string> texts(n);
    std::vector<float> dense_scores(n);
    std::vector<float> sparse_scores(n);
    std::vector<float> hybrid_scores(n);
    std::vector<int32_t> dense_ranks(n);
    std::vector<int32_t> sparse_ranks(n);

    for (size_t i = 0; i < n; ++i) {
        indices[i] = static_cast<int64_t>(results[i].index);
        ids[i] = results[i].doc_id;
        texts[i] = results[i].text;
        dense_scores[i] = results[i].dense_score;
        sparse_scores[i] = results[i].sparse_score;
        hybrid_scores[i] = results[i].hybrid_score;
        dense_ranks[i] = static_cast<int32_t>(results[i].dense_rank);
        sparse_ranks[i] = static_cast<int32_t>(results[i].sparse_rank);
    }

    std::vector<std::shared_ptr<Column>> columns;
    columns.push_back(Column::from_vector(indices, DeviceType::CPU, "index"));
    columns.push_back(Column::from_strings(ids, DeviceType::CPU, "id"));
    columns.push_back(Column::from_strings(texts, DeviceType::CPU, "text"));
    columns.push_back(Column::from_vector(dense_scores, DeviceType::CPU, "dense_score"));
    columns.push_back(Column::from_vector(sparse_scores, DeviceType::CPU, "sparse_score"));
    columns.push_back(Column::from_vector(hybrid_scores, DeviceType::CPU, "hybrid_score"));
    columns.push_back(Column::from_vector(dense_ranks, DeviceType::CPU, "dense_rank"));
    columns.push_back(Column::from_vector(sparse_ranks, DeviceType::CPU, "sparse_rank"));

    // Add requested metadata columns if present in table_
    if (table_) {
        for (const auto& meta_name : metadata_cols) {
            auto meta_col = table_->get_column(meta_name);
            if (!meta_col) continue;

            if (meta_col->type() == DataType::Float32) {
                std::vector<float> vals(n);
                const float* src = meta_col->data<float>();
                for (size_t i = 0; i < n; ++i) vals[i] = src[results[i].index];
                columns.push_back(Column::from_vector(vals, DeviceType::CPU, meta_name));
            } else if (meta_col->type() == DataType::Float64) {
                std::vector<double> vals(n);
                const double* src = meta_col->data<double>();
                for (size_t i = 0; i < n; ++i) vals[i] = src[results[i].index];
                columns.push_back(Column::from_vector(vals, DeviceType::CPU, meta_name));
            } else if (meta_col->type() == DataType::Int32) {
                std::vector<int32_t> vals(n);
                const int32_t* src = meta_col->data<int32_t>();
                for (size_t i = 0; i < n; ++i) vals[i] = src[results[i].index];
                columns.push_back(Column::from_vector(vals, DeviceType::CPU, meta_name));
            } else if (meta_col->type() == DataType::Int64) {
                std::vector<int64_t> vals(n);
                const int64_t* src = meta_col->data<int64_t>();
                for (size_t i = 0; i < n; ++i) vals[i] = src[results[i].index];
                columns.push_back(Column::from_vector(vals, DeviceType::CPU, meta_name));
            } else if (meta_col->type() == DataType::String || meta_col->type() == DataType::Categorical) {
                std::vector<std::string> vals(n);
                for (size_t i = 0; i < n; ++i) vals[i] = std::string(meta_col->get_string(results[i].index));
                columns.push_back(Column::from_strings(vals, DeviceType::CPU, meta_name));
            }
        }
    }

    return Table::create(columns);
}


} // namespace rag
} // namespace openkl
