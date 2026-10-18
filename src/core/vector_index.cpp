#include "openkl/vector/vector_index.hpp"
#include <stdexcept>
#include <cstring>
#include <algorithm>

namespace openkl {
namespace vector {

UnifiedVectorIndex::UnifiedVectorIndex(int64_t dim, const IndexOptions& options)
    : dim_(dim), options_(options) {
    if (dim_ <= 0) {
        throw std::invalid_argument("UnifiedVectorIndex: dim must be positive");
    }

    if (options_.algorithm == IndexAlgorithm::HNSW) {
        HNSWConfig h_cfg;
        h_cfg.M = options_.M;
        h_cfg.M0 = options_.M * 2;
        h_cfg.ef_construction = options_.ef_construction;
        h_cfg.ef_search = options_.ef_search;
        h_cfg.metric = options_.metric;
        hnsw_ = std::make_shared<HNSWIndex>(dim_, h_cfg);
    } else if (options_.algorithm == IndexAlgorithm::IVFPQ) {
        ivf_pq_ = std::make_shared<IVFPQIndex>(dim_, options_.nlist, options_.num_subvectors, options_.metric);
    }
}

int64_t UnifiedVectorIndex::size() const noexcept {
    int64_t total = 0;
    if (options_.algorithm == IndexAlgorithm::HNSW && hnsw_) {
        total = hnsw_->size();
    } else if (options_.algorithm == IndexAlgorithm::IVFPQ && ivf_pq_) {
        total = ivf_pq_->size();
    } else {
        total = static_cast<int64_t>(ids_.size());
    }
    return std::max(int64_t(0), total - static_cast<int64_t>(deleted_ids_.size()));
}

void UnifiedVectorIndex::build(const NDArray& vectors) {
    if (vectors.ndim() != 2 || vectors.shape()[1] != dim_) {
        throw std::invalid_argument("UnifiedVectorIndex::build: vectors must be 2D [N, D]");
    }
    int64_t N = vectors.shape()[0];
    num_vectors_ = N;
    ids_.resize(N);
    for (int64_t i = 0; i < N; ++i) ids_[i] = i;
    deleted_ids_.clear();

    if (options_.algorithm == IndexAlgorithm::HNSW) {
        hnsw_->build(vectors);
    } else if (options_.algorithm == IndexAlgorithm::IVFPQ) {
        ivf_pq_->build(vectors);
    } else { // Flat / IVFFlat
        flat_vectors_ = vectors.astype(DataType::Float32, false)->ascontiguousarray();
    }
}

int64_t UnifiedVectorIndex::add(const NDArray& vector, int64_t id) {
    if (int64_t(vector.size()) != dim_) {
        throw std::invalid_argument("UnifiedVectorIndex::add: vector length must match dim");
    }

    int64_t assigned_id = (id >= 0) ? id : static_cast<int64_t>(ids_.size());
    ids_.push_back(assigned_id);
    num_vectors_ = static_cast<int64_t>(ids_.size());
    deleted_ids_.erase(assigned_id);

    if (options_.algorithm == IndexAlgorithm::HNSW) {
        hnsw_->add(vector, assigned_id);
    } else {
        auto row = vector.reshape({1, dim_});
        if (!flat_vectors_) {
            flat_vectors_ = row->ascontiguousarray();
        } else {
            int64_t old_n = flat_vectors_->shape()[0];
            auto new_mat = NDArray::zeros({old_n + 1, dim_}, DataType::Float32);
            std::memcpy(new_mat->raw_data(), flat_vectors_->raw_data(), old_n * dim_ * sizeof(float));
            std::memcpy(static_cast<float*>(new_mat->raw_data()) + old_n * dim_, row->raw_data(), dim_ * sizeof(float));
            flat_vectors_ = new_mat;
        }
    }

    return assigned_id;
}

void UnifiedVectorIndex::add_batch(const NDArray& vectors) {
    if (vectors.ndim() != 2 || vectors.shape()[1] != dim_) {
        throw std::invalid_argument("UnifiedVectorIndex::add_batch: input must be 2D [N, D]");
    }
    int64_t N = vectors.shape()[0];
    auto v_c = vectors.astype(DataType::Float32, false)->ascontiguousarray();
    const float* ptr = static_cast<const float*>(v_c->raw_data());

    for (int64_t n = 0; n < N; ++n) {
        auto row = NDArray::zeros({dim_}, DataType::Float32);
        std::memcpy(row->raw_data(), ptr + n * dim_, dim_ * sizeof(float));
        add(*row, -1);
    }
}

void UnifiedVectorIndex::remove(int64_t id) {
    deleted_ids_.insert(id);
}

TopKResult UnifiedVectorIndex::search(
    const NDArray& queries,
    int64_t k,
    const NDArray* filter_mask
) const {
    if (num_vectors_ == 0 || k <= 0) {
        int64_t M = queries.ndim() == 2 ? queries.shape()[0] : 1;
        return TopKResult{NDArray::zeros({M, k}, DataType::Int64), NDArray::zeros({M, k}, DataType::Float32)};
    }

    auto q_2d = (queries.ndim() == 1) ? queries.reshape({1, dim_}) : queries.ascontiguousarray();

    if (options_.algorithm == IndexAlgorithm::HNSW && hnsw_) {
        std::shared_ptr<NDArray> hnsw_mask;
        if (!deleted_ids_.empty()) {
            int64_t max_id = 0;
            for (int64_t del_id : deleted_ids_) max_id = std::max(max_id, del_id);
            for (int64_t id : ids_) max_id = std::max(max_id, id);
            hnsw_mask = NDArray::ones({max_id + 1}, DataType::UInt8);
            uint8_t* m_ptr = static_cast<uint8_t*>(hnsw_mask->raw_data());
            for (int64_t del_id : deleted_ids_) {
                if (del_id >= 0 && del_id <= max_id) m_ptr[del_id] = 0;
            }
        }
        const NDArray* active_hnsw_mask = hnsw_mask ? hnsw_mask.get() : filter_mask;
        return hnsw_->search(*q_2d, k, options_.ef_search, active_hnsw_mask);
    } else if (options_.algorithm == IndexAlgorithm::IVFPQ && ivf_pq_) {
        return ivf_pq_->search(*q_2d, k, options_.nprobe, filter_mask);
    } else {
        if (!flat_vectors_ || ids_.empty()) {
            throw std::runtime_error("UnifiedVectorIndex::search: Flat index has no indexed vectors");
        }
        int64_t N = static_cast<int64_t>(ids_.size());
        auto mask = NDArray::zeros({N}, DataType::UInt8);
        uint8_t* mask_ptr = static_cast<uint8_t*>(mask->raw_data());

        const uint8_t* in_mask_ptr = nullptr;
        std::shared_ptr<NDArray> in_mask_c;
        if (filter_mask) {
            in_mask_c = filter_mask->astype(DataType::UInt8, false)->ascontiguousarray();
            in_mask_ptr = static_cast<const uint8_t*>(in_mask_c->raw_data());
        }

        for (int64_t i = 0; i < N; ++i) {
            int64_t orig_id = ids_[i];
            if (deleted_ids_.find(orig_id) != deleted_ids_.end()) {
                mask_ptr[i] = 0;
            } else if (in_mask_ptr && orig_id < int64_t(filter_mask->size()) && in_mask_ptr[orig_id] == 0) {
                mask_ptr[i] = 0;
            } else {
                mask_ptr[i] = 1;
            }
        }

        auto raw_res = batch_top_k(*q_2d, *flat_vectors_, k, options_.metric, mask.get());
        int64_t M = raw_res.indices->shape()[0];
        int64_t K_ret = raw_res.indices->shape()[1];
        int64_t* out_idx = static_cast<int64_t*>(raw_res.indices->raw_data());
        for (int64_t i = 0; i < M * K_ret; ++i) {
            int64_t row_idx = out_idx[i];
            if (row_idx >= 0 && row_idx < N) {
                out_idx[i] = ids_[row_idx];
            }
        }
        return raw_res;
    }
}

} // namespace vector
} // namespace openkl
