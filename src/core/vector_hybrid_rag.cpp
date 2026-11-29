#include "openkl/vector/hybrid_rag.hpp"
#include <cmath>
#include <cctype>
#include <sstream>
#include <algorithm>
#include <unordered_set>
#include <stdexcept>

namespace openkl {
namespace vector {

// ==============================================================================
// BM25LexicalIndex Implementation
// ==============================================================================

BM25LexicalIndex::BM25LexicalIndex(double k1, double b) : k1_(k1), b_(b) {}

std::vector<std::string> BM25LexicalIndex::tokenize(const std::string& text) {
    std::vector<std::string> tokens;
    std::string current;
    for (char ch : text) {
        if (std::isalnum(static_cast<unsigned char>(ch))) {
            current.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
        } else {
            if (!current.empty()) {
                tokens.push_back(std::move(current));
                current.clear();
            }
        }
    }
    if (!current.empty()) {
        tokens.push_back(std::move(current));
    }
    return tokens;
}

void BM25LexicalIndex::build(const std::vector<std::string>& corpus) {
    num_docs_ = corpus.size();
    doc_lengths_.clear();
    postings_.clear();
    idf_cache_.clear();

    if (num_docs_ == 0) return;

    double total_len = 0.0;

    for (size_t doc_id = 0; doc_id < num_docs_; ++doc_id) {
        auto tokens = tokenize(corpus[doc_id]);
        doc_lengths_[static_cast<int64_t>(doc_id)] = static_cast<uint32_t>(tokens.size());
        total_len += static_cast<double>(tokens.size());

        std::unordered_map<std::string, uint32_t> tf_map;
        for (const auto& tok : tokens) {
            tf_map[tok]++;
        }

        for (const auto& [term, count] : tf_map) {
            postings_[term].push_back(Posting{static_cast<int64_t>(doc_id), count});
        }
    }

    avg_doc_len_ = total_len / static_cast<double>(num_docs_);

    // Precompute IDF for all terms
    double N = static_cast<double>(num_docs_);
    for (const auto& [term, plist] : postings_) {
        double n_q = static_cast<double>(plist.size());
        double idf = std::log(1.0 + (N - n_q + 0.5) / (n_q + 0.5));
        idf_cache_[term] = std::max(0.0, idf);
    }
}

void BM25LexicalIndex::add_document(int64_t doc_id, const std::string& text) {
    auto tokens = tokenize(text);
    uint32_t len = static_cast<uint32_t>(tokens.size());

    doc_lengths_[doc_id] = len;
    num_docs_ = doc_lengths_.size();

    std::unordered_map<std::string, uint32_t> tf_map;
    for (const auto& tok : tokens) {
        tf_map[tok]++;
    }

    for (const auto& [term, count] : tf_map) {
        postings_[term].push_back(Posting{doc_id, count});
    }

    // Recompute average doc length
    double total_len = 0.0;
    for (const auto& [id, dl] : doc_lengths_) total_len += dl;
    avg_doc_len_ = (num_docs_ > 0) ? (total_len / static_cast<double>(num_docs_)) : 0.0;

    // Recalculate IDF cache
    double N = static_cast<double>(num_docs_);
    for (const auto& [term, count] : tf_map) {
        double n_q = static_cast<double>(postings_[term].size());
        double idf = std::log(1.0 + (N - n_q + 0.5) / (n_q + 0.5));
        idf_cache_[term] = std::max(0.0, idf);
    }
}

std::vector<std::pair<int64_t, float>> BM25LexicalIndex::search(
    const std::string& query,
    int64_t top_k,
    const std::vector<bool>* filter_mask
) const {
    if (num_docs_ == 0 || top_k <= 0) return {};

    auto query_tokens = tokenize(query);
    if (query_tokens.empty()) return {};

    std::unordered_map<int64_t, float> scores;

    for (const auto& q_term : query_tokens) {
        auto idf_it = idf_cache_.find(q_term);
        if (idf_it == idf_cache_.end()) continue;
        double idf = idf_it->second;

        auto p_it = postings_.find(q_term);
        if (p_it == postings_.end()) continue;

        for (const auto& posting : p_it->second) {
            int64_t doc_id = posting.doc_id;
            if (filter_mask && (static_cast<size_t>(doc_id) >= filter_mask->size() || !(*filter_mask)[doc_id])) {
                continue;
            }

            double tf = static_cast<double>(posting.term_frequency);
            auto dl_it = doc_lengths_.find(doc_id);
            double doc_len = (dl_it != doc_lengths_.end()) ? static_cast<double>(dl_it->second) : avg_doc_len_;

            double denom = tf + k1_ * (1.0 - b_ + b_ * (doc_len / (avg_doc_len_ + 1e-12)));
            double score_term = idf * ((tf * (k1_ + 1.0)) / (denom + 1e-12));

            scores[doc_id] += static_cast<float>(score_term);
        }
    }

    std::vector<std::pair<int64_t, float>> results;
    results.reserve(scores.size());
    for (const auto& [doc_id, score] : scores) {
        results.emplace_back(doc_id, score);
    }

    int64_t cur_k = std::min(top_k, static_cast<int64_t>(results.size()));
    std::partial_sort(results.begin(), results.begin() + cur_k, results.end(),
                      [](const auto& a, const auto& b) { return a.second > b.second; });
    results.resize(cur_k);

    return results;
}

// ==============================================================================
// HybridRAGIndex Implementation
// ==============================================================================

HybridRAGIndex::HybridRAGIndex(int64_t dim, const HybridRAGConfig& config)
    : dim_(dim), config_(config) {
    bm25_ = std::make_shared<BM25LexicalIndex>(config_.bm25_k1, config_.bm25_b);

    HNSWConfig h_cfg;
    h_cfg.metric = config_.metric;
    hnsw_ = std::make_shared<HNSWIndex>(dim_, h_cfg);
}

void HybridRAGIndex::build(const std::vector<std::string>& documents, const NDArray& vectors) {
    if (vectors.ndim() != 2 || vectors.shape()[1] != dim_) {
        throw std::invalid_argument("HybridRAGIndex::build: vectors must be 2D [N, D]");
    }
    if (static_cast<int64_t>(documents.size()) != vectors.shape()[0]) {
        throw std::invalid_argument("HybridRAGIndex::build: document count must match vector count");
    }

    documents_.clear();
    for (size_t i = 0; i < documents.size(); ++i) {
        documents_[static_cast<int64_t>(i)] = documents[i];
    }
    num_docs_ = static_cast<int64_t>(documents.size());

    bm25_->build(documents);
    hnsw_->build(vectors);
}

void HybridRAGIndex::add(int64_t doc_id, const std::string& text, const NDArray& vector) {
    if (int64_t(vector.size()) != dim_) {
        throw std::invalid_argument("HybridRAGIndex::add: vector length must match index dimension");
    }

    documents_[doc_id] = text;
    num_docs_ = static_cast<int64_t>(documents_.size());

    bm25_->add_document(doc_id, text);
    hnsw_->add(vector, doc_id);
}

std::vector<HybridRAGHit> HybridRAGIndex::search(
    const std::string& query_text,
    const NDArray& query_vector,
    int64_t k,
    VectorFusionMode mode,
    float alpha,
    float rrf_k,
    int64_t candidate_pool,
    const NDArray* filter_mask
) const {
    if (num_docs_ == 0 || k <= 0) return {};

    candidate_pool = std::max(k, candidate_pool);

    // 1. Sparse Lexical Search (BM25)
    std::vector<bool> bool_mask;
    const std::vector<bool>* mask_ptr = nullptr;
    if (filter_mask) {
        auto m_c = filter_mask->astype(DataType::UInt8, false)->ascontiguousarray();
        const uint8_t* u_ptr = static_cast<const uint8_t*>(m_c->raw_data());
        bool_mask.resize(num_docs_);
        for (int64_t i = 0; i < num_docs_ && i < int64_t(filter_mask->size()); ++i) {
            bool_mask[i] = (u_ptr[i] != 0);
        }
        mask_ptr = &bool_mask;
    }

    auto sparse_candidates = bm25_->search(query_text, candidate_pool, mask_ptr);

    // 2. Dense Semantic Search (HNSW)
    auto q_2d = (query_vector.ndim() == 1) ? query_vector.reshape({1, dim_}) : query_vector.ascontiguousarray();
    auto dense_topk = hnsw_->search(*q_2d, candidate_pool, candidate_pool, filter_mask);

    const int64_t* d_idx_ptr = static_cast<const int64_t*>(dense_topk.indices->raw_data());
    const float* d_sco_ptr = static_cast<const float*>(dense_topk.scores->raw_data());
    int64_t dense_count = dense_topk.indices->shape()[1];

    // Collect all candidate document IDs
    std::unordered_map<int64_t, HybridRAGHit> hit_map;

    for (int64_t i = 0; i < dense_count; ++i) {
        int64_t id = d_idx_ptr[i];
        auto doc_it = documents_.find(id);
        if (doc_it == documents_.end()) continue;
        auto& hit = hit_map[id];
        hit.doc_id = id;
        hit.text = doc_it->second;
        hit.dense_score = d_sco_ptr[i];
        hit.dense_rank = static_cast<int32_t>(i + 1);
    }

    for (size_t i = 0; i < sparse_candidates.size(); ++i) {
        int64_t id = sparse_candidates[i].first;
        float sco = sparse_candidates[i].second;
        auto doc_it = documents_.find(id);
        if (doc_it == documents_.end()) continue;
        auto& hit = hit_map[id];
        hit.doc_id = id;
        hit.text = doc_it->second;
        hit.sparse_score = sco;
        hit.sparse_rank = static_cast<int32_t>(i + 1);
    }

    // 3. Fusion Scoring
    if (mode == VectorFusionMode::RRF) {
        for (auto& [id, hit] : hit_map) {
            float rrf_dense = (hit.dense_rank > 0) ? (1.0f / (rrf_k + static_cast<float>(hit.dense_rank))) : 0.0f;
            float rrf_sparse = (hit.sparse_rank > 0) ? (1.0f / (rrf_k + static_cast<float>(hit.sparse_rank))) : 0.0f;
            hit.fused_score = rrf_dense + rrf_sparse;
        }
    } else if (mode == VectorFusionMode::LinearCombination) {
        // Min-max normalization for dense and sparse scores
        float min_d = std::numeric_limits<float>::infinity(), max_d = -std::numeric_limits<float>::infinity();
        float min_s = std::numeric_limits<float>::infinity(), max_s = -std::numeric_limits<float>::infinity();

        for (const auto& [id, hit] : hit_map) {
            if (hit.dense_rank > 0) {
                min_d = std::min(min_d, hit.dense_score);
                max_d = std::max(max_d, hit.dense_score);
            }
            if (hit.sparse_rank > 0) {
                min_s = std::min(min_s, hit.sparse_score);
                max_s = std::max(max_s, hit.sparse_score);
            }
        }

        float range_d = (max_d > min_d) ? (max_d - min_d) : 1.0f;
        float range_s = (max_s > min_s) ? (max_s - min_s) : 1.0f;

        for (auto& [id, hit] : hit_map) {
            float norm_d = (hit.dense_rank > 0) ? ((hit.dense_score - min_d) / range_d) : 0.0f;
            float norm_s = (hit.sparse_rank > 0) ? ((hit.sparse_score - min_s) / range_s) : 0.0f;
            hit.fused_score = alpha * norm_d + (1.0f - alpha) * norm_s;
        }
    } else if (mode == VectorFusionMode::DenseOnly) {
        for (auto& [id, hit] : hit_map) {
            hit.fused_score = hit.dense_score;
        }
    } else { // SparseOnly
        for (auto& [id, hit] : hit_map) {
            hit.fused_score = hit.sparse_score;
        }
    }

    std::vector<HybridRAGHit> hits;
    hits.reserve(hit_map.size());
    for (const auto& [id, hit] : hit_map) {
        hits.push_back(hit);
    }

    int64_t top_hits = std::min(k, static_cast<int64_t>(hits.size()));
    std::partial_sort(hits.begin(), hits.begin() + top_hits, hits.end(),
                      [](const auto& a, const auto& b) { return a.fused_score > b.fused_score; });
    hits.resize(top_hits);

    return hits;
}

} // namespace vector
} // namespace openkl
