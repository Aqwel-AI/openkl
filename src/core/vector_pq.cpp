#include "openkl/vector/pq.hpp"
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <random>
#include <cstring>
#include <limits>

namespace openkl {
namespace vector {

namespace {

inline float l2_sub(const float* a, const float* b, int64_t d) {
    float sum = 0.0f;
    for (int64_t i = 0; i < d; ++i) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

} // namespace

// ==============================================================================
// ProductQuantizer Implementation
// ==============================================================================

ProductQuantizer::ProductQuantizer(int64_t dim, int64_t num_subvectors, int64_t num_centroids)
    : dim_(dim), num_subvectors_(num_subvectors), num_centroids_(num_centroids) {
    if (dim_ <= 0 || num_subvectors_ <= 0 || num_centroids_ <= 0) {
        throw std::invalid_argument("ProductQuantizer: dimensions must be positive");
    }
    if (dim_ % num_subvectors_ != 0) {
        throw std::invalid_argument("ProductQuantizer: dim must be divisible by num_subvectors");
    }
    if (num_centroids_ > 256) {
        throw std::invalid_argument("ProductQuantizer: num_centroids cannot exceed 256 for 1-byte codebook");
    }
    sub_dim_ = dim_ / num_subvectors_;
    centroids_ = NDArray::zeros({num_subvectors_, num_centroids_, sub_dim_}, DataType::Float32);
}

void ProductQuantizer::train(const NDArray& training_vectors, int64_t max_iters) {
    if (training_vectors.ndim() != 2 || training_vectors.shape()[1] != dim_) {
        throw std::invalid_argument("ProductQuantizer::train: input must be 2D [N, D]");
    }
    int64_t N = training_vectors.shape()[0];
    if (N <= 0) {
        throw std::invalid_argument("ProductQuantizer::train: training set cannot be empty");
    }
    if (N < num_centroids_) {
        num_centroids_ = N;
        centroids_ = NDArray::zeros({num_subvectors_, num_centroids_, sub_dim_}, DataType::Float32);
    }

    auto tr_c = training_vectors.astype(DataType::Float32, false)->ascontiguousarray();
    const float* tr_ptr = static_cast<const float*>(tr_c->raw_data());
    float* cent_ptr = static_cast<float*>(centroids_->raw_data());

    // Train each sub-space independently using K-Means
    #pragma omp parallel for schedule(dynamic)
    for (int64_t m = 0; m < num_subvectors_; ++m) {
        float* m_cent = cent_ptr + m * (num_centroids_ * sub_dim_);

        // 1. Initialize centroids by uniform sampling
        for (int64_t k = 0; k < num_centroids_; ++k) {
            int64_t sample_idx = (k * (N / num_centroids_)) % N;
            const float* src = tr_ptr + sample_idx * dim_ + m * sub_dim_;
            std::memcpy(m_cent + k * sub_dim_, src, sub_dim_ * sizeof(float));
        }

        std::vector<int64_t> cluster_counts(num_centroids_, 0);
        std::vector<float> accum(num_centroids_ * sub_dim_, 0.0f);

        for (int64_t iter = 0; iter < max_iters; ++iter) {
            std::fill(cluster_counts.begin(), cluster_counts.end(), 0);
            std::fill(accum.begin(), accum.end(), 0.0f);

            // Assignment step
            for (int64_t n = 0; n < N; ++n) {
                const float* sub_vec = tr_ptr + n * dim_ + m * sub_dim_;
                float min_d = std::numeric_limits<float>::infinity();
                int64_t best_k = 0;

                for (int64_t k = 0; k < num_centroids_; ++k) {
                    float d = l2_sub(sub_vec, m_cent + k * sub_dim_, sub_dim_);
                    if (d < min_d) {
                        min_d = d;
                        best_k = k;
                    }
                }

                cluster_counts[best_k]++;
                float* acc_k = accum.data() + best_k * sub_dim_;
                for (int64_t d = 0; d < sub_dim_; ++d) {
                    acc_k[d] += sub_vec[d];
                }
            }

            // Update step
            for (int64_t k = 0; k < num_centroids_; ++k) {
                if (cluster_counts[k] > 0) {
                    float inv = 1.0f / static_cast<float>(cluster_counts[k]);
                    float* cent_k = m_cent + k * sub_dim_;
                    const float* acc_k = accum.data() + k * sub_dim_;
                    for (int64_t d = 0; d < sub_dim_; ++d) {
                        cent_k[d] = acc_k[d] * inv;
                    }
                }
            }
        }
    }

    is_trained_ = true;
}

std::shared_ptr<NDArray> ProductQuantizer::encode(const NDArray& vectors) const {
    if (!is_trained_) {
        throw std::runtime_error("ProductQuantizer::encode: quantizer is not trained");
    }
    if (vectors.ndim() != 2 || vectors.shape()[1] != dim_) {
        throw std::invalid_argument("ProductQuantizer::encode: vectors must be 2D [N, D]");
    }
    int64_t N = vectors.shape()[0];

    auto v_c = vectors.astype(DataType::Float32, false)->ascontiguousarray();
    const float* v_ptr = static_cast<const float*>(v_c->raw_data());
    const float* cent_ptr = static_cast<const float*>(centroids_->raw_data());

    auto codes = NDArray::zeros({N, num_subvectors_}, DataType::UInt8);
    uint8_t* code_ptr = static_cast<uint8_t*>(codes->raw_data());

    #pragma omp parallel for schedule(static)
    for (int64_t n = 0; n < N; ++n) {
        const float* vec = v_ptr + n * dim_;
        uint8_t* c_vec = code_ptr + n * num_subvectors_;

        for (int64_t m = 0; m < num_subvectors_; ++m) {
            const float* sub_vec = vec + m * sub_dim_;
            const float* m_cent = cent_ptr + m * (num_centroids_ * sub_dim_);

            float min_d = std::numeric_limits<float>::infinity();
            uint8_t best_k = 0;

            for (int64_t k = 0; k < num_centroids_; ++k) {
                float d = l2_sub(sub_vec, m_cent + k * sub_dim_, sub_dim_);
                if (d < min_d) {
                    min_d = d;
                    best_k = static_cast<uint8_t>(k);
                }
            }
            c_vec[m] = best_k;
        }
    }

    return codes;
}

std::shared_ptr<NDArray> ProductQuantizer::decode(const NDArray& codes) const {
    if (!is_trained_) {
        throw std::runtime_error("ProductQuantizer::decode: quantizer is not trained");
    }
    if (codes.ndim() != 2 || codes.shape()[1] != num_subvectors_) {
        throw std::invalid_argument("ProductQuantizer::decode: codes must be 2D [N, M]");
    }
    int64_t N = codes.shape()[0];

    auto c_c = codes.astype(DataType::UInt8, false)->ascontiguousarray();
    const uint8_t* code_ptr = static_cast<const uint8_t*>(c_c->raw_data());
    const float* cent_ptr = static_cast<const float*>(centroids_->raw_data());

    auto reconstructed = NDArray::zeros({N, dim_}, DataType::Float32);
    float* rec_ptr = static_cast<float*>(reconstructed->raw_data());

    #pragma omp parallel for schedule(static)
    for (int64_t n = 0; n < N; ++n) {
        const uint8_t* c_vec = code_ptr + n * num_subvectors_;
        float* rec_vec = rec_ptr + n * dim_;

        for (int64_t m = 0; m < num_subvectors_; ++m) {
            uint8_t k = c_vec[m];
            const float* sub_cent = cent_ptr + m * (num_centroids_ * sub_dim_) + k * sub_dim_;
            std::memcpy(rec_vec + m * sub_dim_, sub_cent, sub_dim_ * sizeof(float));
        }
    }

    return reconstructed;
}

std::shared_ptr<NDArray> ProductQuantizer::compute_adc_table(const NDArray& query) const {
    if (!is_trained_) {
        throw std::runtime_error("ProductQuantizer::compute_adc_table: quantizer not trained");
    }
    if (int64_t(query.size()) != dim_) {
        throw std::invalid_argument("ProductQuantizer::compute_adc_table: query length must equal dim");
    }

    auto q_c = query.astype(DataType::Float32, false)->ascontiguousarray();
    const float* q_ptr = static_cast<const float*>(q_c->raw_data());
    const float* cent_ptr = static_cast<const float*>(centroids_->raw_data());

    auto table = NDArray::zeros({num_subvectors_, num_centroids_}, DataType::Float32);
    float* tbl_ptr = static_cast<float*>(table->raw_data());

    for (int64_t m = 0; m < num_subvectors_; ++m) {
        const float* q_sub = q_ptr + m * sub_dim_;
        const float* m_cent = cent_ptr + m * (num_centroids_ * sub_dim_);
        float* tbl_row = tbl_ptr + m * num_centroids_;

        for (int64_t k = 0; k < num_centroids_; ++k) {
            tbl_row[k] = l2_sub(q_sub, m_cent + k * sub_dim_, sub_dim_);
        }
    }

    return table;
}

std::shared_ptr<NDArray> ProductQuantizer::adc_distances(const NDArray& query, const NDArray& codes) const {
    auto adc_table = compute_adc_table(query);
    const float* tbl_ptr = static_cast<const float*>(adc_table->raw_data());

    int64_t N = codes.shape()[0];
    auto c_c = codes.astype(DataType::UInt8, false)->ascontiguousarray();
    const uint8_t* code_ptr = static_cast<const uint8_t*>(c_c->raw_data());

    auto dists = NDArray::zeros({N}, DataType::Float32);
    float* dist_ptr = static_cast<float*>(dists->raw_data());

    #pragma omp parallel for schedule(static)
    for (int64_t n = 0; n < N; ++n) {
        const uint8_t* c_vec = code_ptr + n * num_subvectors_;
        float sum = 0.0f;
        for (int64_t m = 0; m < num_subvectors_; ++m) {
            sum += tbl_ptr[m * num_centroids_ + c_vec[m]];
        }
        dist_ptr[n] = sum;
    }

    return dists;
}

// ==============================================================================
// IVFPQIndex Implementation
// ==============================================================================

IVFPQIndex::IVFPQIndex(int64_t dim, int64_t nlist, int64_t num_subvectors, DistanceMetric metric)
    : dim_(dim), nlist_(nlist), num_subvectors_(num_subvectors), metric_(metric) {
    if (dim_ <= 0 || nlist_ <= 0 || num_subvectors_ <= 0) {
        throw std::invalid_argument("IVFPQIndex: dimensions and nlist must be positive");
    }
    pq_ = std::make_shared<ProductQuantizer>(dim_, num_subvectors_, 256);
    coarse_centroids_ = NDArray::zeros({nlist_, dim_}, DataType::Float32);
    inv_ids_.resize(nlist_);
    inv_codes_.resize(nlist_);
}

double IVFPQIndex::compression_ratio() const noexcept {
    if (num_vectors_ == 0) return pq_->compression_ratio();
    double uncompressed = static_cast<double>(num_vectors_ * dim_ * 4);
    double compressed = static_cast<double>(num_vectors_ * (num_subvectors_ + 8) + nlist_ * dim_ * 4);
    return uncompressed / compressed;
}

void IVFPQIndex::build(const NDArray& vectors, int64_t max_iters) {
    if (vectors.ndim() != 2 || vectors.shape()[1] != dim_) {
        throw std::invalid_argument("IVFPQIndex::build: vectors must be 2D [N, D]");
    }
    int64_t N = vectors.shape()[0];
    if (N < nlist_) {
        throw std::invalid_argument("IVFPQIndex::build: number of vectors must be >= nlist");
    }

    num_vectors_ = N;
    auto v_c = vectors.astype(DataType::Float32, false)->ascontiguousarray();
    const float* v_ptr = static_cast<const float*>(v_c->raw_data());
    float* coarse_ptr = static_cast<float*>(coarse_centroids_->raw_data());

    // 1. Train coarse centroids via K-Means
    for (int64_t c = 0; c < nlist_; ++c) {
        int64_t s_idx = (c * (N / nlist_)) % N;
        std::memcpy(coarse_ptr + c * dim_, v_ptr + s_idx * dim_, dim_ * sizeof(float));
    }

    std::vector<int64_t> cluster_assignments(N);
    std::vector<int64_t> cluster_counts(nlist_, 0);
    std::vector<float> accum(nlist_ * dim_, 0.0f);

    for (int64_t iter = 0; iter < max_iters; ++iter) {
        std::fill(cluster_counts.begin(), cluster_counts.end(), 0);
        std::fill(accum.begin(), accum.end(), 0.0f);

        for (int64_t n = 0; n < N; ++n) {
            const float* vec = v_ptr + n * dim_;
            float min_d = std::numeric_limits<float>::infinity();
            int64_t best_c = 0;

            for (int64_t c = 0; c < nlist_; ++c) {
                float d = l2_sub(vec, coarse_ptr + c * dim_, dim_);
                if (d < min_d) {
                    min_d = d;
                    best_c = c;
                }
            }

            cluster_assignments[n] = best_c;
            cluster_counts[best_c]++;
            float* acc_c = accum.data() + best_c * dim_;
            for (int64_t d = 0; d < dim_; ++d) {
                acc_c[d] += vec[d];
            }
        }

        for (int64_t c = 0; c < nlist_; ++c) {
            if (cluster_counts[c] > 0) {
                float inv = 1.0f / static_cast<float>(cluster_counts[c]);
                float* c_ptr = coarse_ptr + c * dim_;
                const float* acc_c = accum.data() + c * dim_;
                for (int64_t d = 0; d < dim_; ++d) {
                    c_ptr[d] = acc_c[d] * inv;
                }
            }
        }
    }

    // 2. Compute residuals and train ProductQuantizer on residuals
    auto residuals = NDArray::zeros({N, dim_}, DataType::Float32);
    float* res_ptr = static_cast<float*>(residuals->raw_data());

    for (int64_t n = 0; n < N; ++n) {
        int64_t c = cluster_assignments[n];
        const float* vec = v_ptr + n * dim_;
        const float* cent = coarse_ptr + c * dim_;
        float* res = res_ptr + n * dim_;
        for (int64_t d = 0; d < dim_; ++d) {
            res[d] = vec[d] - cent[d];
        }
    }

    pq_->train(*residuals, max_iters);
    auto codes = pq_->encode(*residuals);
    const uint8_t* code_ptr = static_cast<const uint8_t*>(codes->raw_data());

    // 3. Populate inverted lists
    for (int64_t c = 0; c < nlist_; ++c) {
        inv_ids_[c].clear();
        inv_codes_[c].clear();
    }

    for (int64_t n = 0; n < N; ++n) {
        int64_t c = cluster_assignments[n];
        inv_ids_[c].push_back(n);
        const uint8_t* c_row = code_ptr + n * num_subvectors_;
        inv_codes_[c].insert(inv_codes_[c].end(), c_row, c_row + num_subvectors_);
    }
}

TopKResult IVFPQIndex::search(
    const NDArray& queries,
    int64_t k,
    int64_t nprobe,
    const NDArray* filter_mask
) const {
    if (queries.ndim() != 2 || queries.shape()[1] != dim_) {
        throw std::invalid_argument("IVFPQIndex::search: queries must be 2D [M, D]");
    }
    int64_t M = queries.shape()[0];
    int64_t top_k = std::min(k, num_vectors_);
    nprobe = std::clamp(nprobe, int64_t(1), nlist_);

    auto q_c = queries.astype(DataType::Float32, false)->ascontiguousarray();
    const float* q_ptr = static_cast<const float*>(q_c->raw_data());
    const float* coarse_ptr = static_cast<const float*>(coarse_centroids_->raw_data());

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

    #pragma omp parallel for schedule(dynamic)
    for (int64_t m = 0; m < M; ++m) {
        const float* q_vec = q_ptr + m * dim_;

        // 1. Find nprobe closest coarse centroids
        std::vector<std::pair<float, int64_t>> coarse_dists;
        coarse_dists.reserve(nlist_);
        for (int64_t c = 0; c < nlist_; ++c) {
            float d = l2_sub(q_vec, coarse_ptr + c * dim_, dim_);
            coarse_dists.emplace_back(d, c);
        }
        std::partial_sort(coarse_dists.begin(), coarse_dists.begin() + nprobe, coarse_dists.end());

        // 2. Scan inverted lists for probed centroids using ADC
        std::vector<std::pair<float, int64_t>> candidates;

        for (int64_t p = 0; p < nprobe; ++p) {
            int64_t c = coarse_dists[p].second;
            const auto& ids = inv_ids_[c];
            if (ids.empty()) continue;

            const auto& codes = inv_codes_[c];
            const float* cent = coarse_ptr + c * dim_;

            // Compute query residual: q_res = q - coarse_centroid
            std::vector<float> q_res(dim_);
            for (int64_t d = 0; d < dim_; ++d) {
                q_res[d] = q_vec[d] - cent[d];
            }

            auto q_res_arr = NDArray::zeros({dim_}, DataType::Float32);
            std::memcpy(q_res_arr->raw_data(), q_res.data(), dim_ * sizeof(float));

            auto adc_tbl = pq_->compute_adc_table(*q_res_arr);
            const float* tbl_ptr = static_cast<const float*>(adc_tbl->raw_data());
            int64_t K_cent = pq_->num_centroids();

            int64_t cluster_size = static_cast<int64_t>(ids.size());
            for (int64_t item = 0; item < cluster_size; ++item) {
                int64_t orig_id = ids[item];
                if (mask_ptr && mask_ptr[orig_id] == 0) continue;

                const uint8_t* c_row = codes.data() + item * num_subvectors_;
                float dist_approx = 0.0f;
                for (int64_t sub = 0; sub < num_subvectors_; ++sub) {
                    dist_approx += tbl_ptr[sub * K_cent + c_row[sub]];
                }
                candidates.emplace_back(dist_approx, orig_id);
            }
        }

        int64_t cur_k = std::min(top_k, static_cast<int64_t>(candidates.size()));
        std::partial_sort(candidates.begin(), candidates.begin() + cur_k, candidates.end());

        int64_t* m_idx = idx_ptr + m * top_k;
        float* m_sco = sco_ptr + m * top_k;

        for (int64_t i = 0; i < top_k; ++i) {
            if (i < cur_k) {
                m_idx[i] = candidates[i].second;
                m_sco[i] = candidates[i].first;
            } else {
                m_idx[i] = -1;
                m_sco[i] = std::numeric_limits<float>::infinity();
            }
        }
    }

    return TopKResult{out_indices, out_scores};
}

} // namespace vector
} // namespace openkl
