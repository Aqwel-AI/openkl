#include "openkl/transformer/paged_cache.hpp"
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <limits>
#include <cstring>

namespace openkl {
namespace transformer {

// ==============================================================================
// Phase 243: PagedKVCache Implementation
// ==============================================================================

PagedKVCache::PagedKVCache(const PagedCacheConfig& config)
    : config_(config) {
    if (config_.num_blocks <= 0 || config_.block_size <= 0 || config_.num_heads <= 0 || config_.head_dim <= 0) {
        throw std::invalid_argument("PagedKVCache: all config dimensions must be strictly positive");
    }

    // Allocate physical pools: [num_blocks, block_size, num_heads, head_dim]
    std::vector<int64_t> pool_shape = {config_.num_blocks, config_.block_size, config_.num_heads, config_.head_dim};
    key_pool_ = NDArray::zeros(pool_shape, config_.dtype);
    val_pool_ = NDArray::zeros(pool_shape, config_.dtype);

    for (int32_t i = 0; i < static_cast<int32_t>(config_.num_blocks); ++i) {
        free_blocks_.push_back(i);
        block_ref_counts_[i] = 0;
    }
}

int32_t PagedKVCache::allocate_block() {
    if (free_blocks_.empty()) {
        throw std::runtime_error("PagedKVCache: out of physical blocks in memory pool");
    }
    int32_t blk = free_blocks_.front();
    free_blocks_.pop_front();
    block_ref_counts_[blk] = 1;
    return blk;
}

void PagedKVCache::release_block(int32_t block_id) {
    if (--block_ref_counts_[block_id] <= 0) {
        block_ref_counts_[block_id] = 0;
        free_blocks_.push_back(block_id);
    }
}

int64_t PagedKVCache::create_sequence() {
    int64_t id = next_seq_id_++;
    block_tables_[id] = {};
    seq_lengths_[id] = 0;
    return id;
}

void PagedKVCache::free_sequence(int64_t seq_id) {
    auto it = block_tables_.find(seq_id);
    if (it == block_tables_.end()) return;

    for (int32_t blk : it->second) {
        release_block(blk);
    }
    block_tables_.erase(it);
    seq_lengths_.erase(seq_id);
}

int64_t PagedKVCache::fork_sequence(int64_t parent_seq_id) {
    auto it = block_tables_.find(parent_seq_id);
    if (it == block_tables_.end()) {
        throw std::invalid_argument("PagedKVCache: parent_seq_id not found");
    }

    int64_t child_id = next_seq_id_++;
    block_tables_[child_id] = it->second;
    seq_lengths_[child_id] = seq_lengths_[parent_seq_id];

    // Increment reference counts of all shared physical blocks (COW / prefix caching)
    for (int32_t blk : it->second) {
        block_ref_counts_[blk]++;
    }

    return child_id;
}

void PagedKVCache::append_token(int64_t seq_id, const NDArray& key_token, const NDArray& val_token) {
    auto it = block_tables_.find(seq_id);
    if (it == block_tables_.end()) {
        throw std::invalid_argument("PagedKVCache: sequence not found");
    }

    int64_t curr_len = seq_lengths_[seq_id];
    int64_t slot = curr_len % config_.block_size;

    int32_t blk_id = -1;
    if (slot == 0) {
        blk_id = allocate_block();
        it->second.push_back(blk_id);
    } else {
        blk_id = it->second.back();
    }

    // Ensure inputs are contiguous float32
    auto k_c = key_token.astype(DataType::Float32, false)->ascontiguousarray();
    auto v_c = val_token.astype(DataType::Float32, false)->ascontiguousarray();

    const float* k_src = static_cast<const float*>(k_c->raw_data());
    const float* v_src = static_cast<const float*>(v_c->raw_data());

    float* k_dst = static_cast<float*>(key_pool_->raw_data());
    float* v_dst = static_cast<float*>(val_pool_->raw_data());

    int64_t token_elements = config_.num_heads * config_.head_dim;
    int64_t block_offset = blk_id * (config_.block_size * token_elements);
    int64_t slot_offset = block_offset + slot * token_elements;

    std::memcpy(k_dst + slot_offset, k_src, token_elements * sizeof(float));
    std::memcpy(v_dst + slot_offset, v_src, token_elements * sizeof(float));

    seq_lengths_[seq_id] = curr_len + 1;
}

void PagedKVCache::append_sequence(int64_t seq_id, const NDArray& keys, const NDArray& values) {
    // keys, values: [seq_len, num_heads, head_dim]
    int64_t seq_len = keys.shape()[0];
    int64_t token_elements = config_.num_heads * config_.head_dim;

    auto k_c = keys.astype(DataType::Float32, false)->ascontiguousarray();
    auto v_c = values.astype(DataType::Float32, false)->ascontiguousarray();

    const float* k_ptr = static_cast<const float*>(k_c->raw_data());
    const float* v_ptr = static_cast<const float*>(v_c->raw_data());

    for (int64_t t = 0; t < seq_len; ++t) {
        auto k_tok = NDArray::from_raw_data(k_ptr + t * token_elements, {config_.num_heads, config_.head_dim}, DataType::Float32, DeviceType::CPU, false);
        auto v_tok = NDArray::from_raw_data(v_ptr + t * token_elements, {config_.num_heads, config_.head_dim}, DataType::Float32, DeviceType::CPU, false);
        append_token(seq_id, *k_tok, *v_tok);
    }
}

int64_t PagedKVCache::get_seq_length(int64_t seq_id) const {
    auto it = seq_lengths_.find(seq_id);
    return (it != seq_lengths_.end()) ? it->second : 0;
}

std::vector<int32_t> PagedKVCache::get_block_table(int64_t seq_id) const {
    auto it = block_tables_.find(seq_id);
    return (it != block_tables_.end()) ? it->second : std::vector<int32_t>{};
}

int64_t PagedKVCache::num_free_blocks() const {
    return static_cast<int64_t>(free_blocks_.size());
}

std::shared_ptr<NDArray> PagedKVCache::paged_attention_decode(
    const NDArray& query,
    const std::vector<int64_t>& seq_ids,
    float scale
) {
    int64_t num_seqs = static_cast<int64_t>(seq_ids.size());
    int64_t H = config_.num_heads;
    int64_t d = config_.head_dim;
    float sc = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(d)));

    auto out = NDArray::zeros({num_seqs, H, d}, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());

    auto q_c = query.astype(DataType::Float32, false)->ascontiguousarray();
    const float* q_ptr = static_cast<const float*>(q_c->raw_data());
    const float* k_pool = static_cast<const float*>(key_pool_->raw_data());
    const float* v_pool = static_cast<const float*>(val_pool_->raw_data());

    int64_t token_elements = H * d;

    for (int64_t s = 0; s < num_seqs; ++s) {
        int64_t seq_id = seq_ids[s];
        auto len_it = seq_lengths_.find(seq_id);
        if (len_it == seq_lengths_.end() || len_it->second == 0) continue;

        int64_t seq_len = len_it->second;
        const auto& blk_table = block_tables_.at(seq_id);

        for (int64_t h = 0; h < H; ++h) {
            const float* q_vec = q_ptr + (s * H + h) * d;
            float* o_vec = out_ptr + (s * H + h) * d;

            std::vector<float> scores(seq_len);
            float max_s = -std::numeric_limits<float>::infinity();

            // 1. Compute dot products across all physical blocks
            for (int64_t t = 0; t < seq_len; ++t) {
                int64_t blk_idx = t / config_.block_size;
                int32_t blk_id = blk_table[blk_idx];
                int64_t slot = t % config_.block_size;

                int64_t offset = blk_id * (config_.block_size * token_elements) + slot * token_elements + h * d;
                const float* k_vec = k_pool + offset;

                float dot = 0.0f;
                for (int64_t dim_idx = 0; dim_idx < d; ++dim_idx) {
                    dot += q_vec[dim_idx] * k_vec[dim_idx];
                }
                dot *= sc;
                scores[t] = dot;
                max_s = std::max(max_s, dot);
            }

            // 2. Softmax normalization
            float sum_exp = 0.0f;
            for (int64_t t = 0; t < seq_len; ++t) {
                scores[t] = std::exp(scores[t] - max_s);
                sum_exp += scores[t];
            }
            float inv_sum = sum_exp > 0.0f ? (1.0f / sum_exp) : 0.0f;

            // 3. Context accumulation from value pool
            for (int64_t t = 0; t < seq_len; ++t) {
                float p = scores[t] * inv_sum;
                if (p <= 0.0f) continue;

                int64_t blk_idx = t / config_.block_size;
                int32_t blk_id = blk_table[blk_idx];
                int64_t slot = t % config_.block_size;

                int64_t offset = blk_id * (config_.block_size * token_elements) + slot * token_elements + h * d;
                const float* v_vec = v_pool + offset;

                for (int64_t dim_idx = 0; dim_idx < d; ++dim_idx) {
                    o_vec[dim_idx] += p * v_vec[dim_idx];
                }
            }
        }
    }

    return out;
}

// ==============================================================================
// Phase 244: QuantizedPagedKVCache Implementation
// ==============================================================================

QuantizedPagedKVCache::QuantizedPagedKVCache(const PagedCacheConfig& config, CacheQuantMode quant_mode)
    : PagedKVCache(config), quant_mode_(quant_mode) {
    std::vector<int64_t> pool_shape = {config_.num_blocks, config_.block_size, config_.num_heads, config_.head_dim};
    key_quant_pool_ = NDArray::zeros(pool_shape, DataType::Int8);
    val_quant_pool_ = NDArray::zeros(pool_shape, DataType::Int8);

    std::vector<int64_t> scale_shape = {config_.num_blocks, config_.block_size, config_.num_heads};
    key_scales_ = NDArray::zeros(scale_shape, DataType::Float32);
    val_scales_ = NDArray::zeros(scale_shape, DataType::Float32);
}

double QuantizedPagedKVCache::compression_ratio() const {
    // 32-bit float -> 8-bit int (4x) with minor per-head scale overhead
    double float_bytes = static_cast<double>(config_.num_blocks * config_.block_size * config_.num_heads * config_.head_dim * 4);
    double quant_bytes = static_cast<double>(config_.num_blocks * config_.block_size * config_.num_heads * config_.head_dim * 1)
                       + static_cast<double>(config_.num_blocks * config_.block_size * config_.num_heads * 4);
    return float_bytes / quant_bytes;
}

void QuantizedPagedKVCache::append_token_quantized(int64_t seq_id, const NDArray& key_token, const NDArray& val_token) {
    auto it = block_tables_.find(seq_id);
    if (it == block_tables_.end()) {
        throw std::invalid_argument("QuantizedPagedKVCache: sequence not found");
    }

    int64_t curr_len = seq_lengths_[seq_id];
    int64_t slot = curr_len % config_.block_size;

    int32_t blk_id = -1;
    if (slot == 0) {
        blk_id = allocate_block();
        it->second.push_back(blk_id);
    } else {
        blk_id = it->second.back();
    }

    auto k_c = key_token.astype(DataType::Float32, false)->ascontiguousarray();
    auto v_c = val_token.astype(DataType::Float32, false)->ascontiguousarray();

    const float* k_src = static_cast<const float*>(k_c->raw_data());
    const float* v_src = static_cast<const float*>(v_c->raw_data());

    int8_t* k_q = static_cast<int8_t*>(key_quant_pool_->raw_data());
    int8_t* v_q = static_cast<int8_t*>(val_quant_pool_->raw_data());
    float* k_sc = static_cast<float*>(key_scales_->raw_data());
    float* v_sc = static_cast<float*>(val_scales_->raw_data());

    int64_t H = config_.num_heads;
    int64_t d = config_.head_dim;
    int64_t token_elements = H * d;
    int64_t blk_offset = blk_id * (config_.block_size * token_elements) + slot * token_elements;
    int64_t scale_offset = blk_id * (config_.block_size * H) + slot * H;

    // Symmetric INT8 Quantization per head: s = max(|x|) / 127.0
    for (int64_t h = 0; h < H; ++h) {
        float max_k = 0.0f;
        float max_v = 0.0f;
        for (int64_t dim_idx = 0; dim_idx < d; ++dim_idx) {
            max_k = std::max(max_k, std::abs(k_src[h * d + dim_idx]));
            max_v = std::max(max_v, std::abs(v_src[h * d + dim_idx]));
        }

        float s_k = max_k > 0.0f ? (max_k / 127.0f) : 1.0f;
        float s_v = max_v > 0.0f ? (max_v / 127.0f) : 1.0f;
        k_sc[scale_offset + h] = s_k;
        v_sc[scale_offset + h] = s_v;

        float inv_sk = 1.0f / s_k;
        float inv_sv = 1.0f / s_v;

        for (int64_t dim_idx = 0; dim_idx < d; ++dim_idx) {
            float val_k = k_src[h * d + dim_idx] * inv_sk;
            float val_v = v_src[h * d + dim_idx] * inv_sv;
            int q_k = static_cast<int>(std::round(val_k));
            int q_v = static_cast<int>(std::round(val_v));

            k_q[blk_offset + h * d + dim_idx] = static_cast<int8_t>(std::clamp(q_k, -128, 127));
            v_q[blk_offset + h * d + dim_idx] = static_cast<int8_t>(std::clamp(q_v, -128, 127));
        }
    }

    seq_lengths_[seq_id] = curr_len + 1;
}

std::shared_ptr<NDArray> QuantizedPagedKVCache::paged_attention_decode_quantized(
    const NDArray& query,
    const std::vector<int64_t>& seq_ids,
    float scale
) {
    int64_t num_seqs = static_cast<int64_t>(seq_ids.size());
    int64_t H = config_.num_heads;
    int64_t d = config_.head_dim;
    float sc = scale > 0.0f ? scale : (1.0f / std::sqrt(static_cast<float>(d)));

    auto out = NDArray::zeros({num_seqs, H, d}, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());

    auto q_c = query.astype(DataType::Float32, false)->ascontiguousarray();
    const float* q_ptr = static_cast<const float*>(q_c->raw_data());

    const int8_t* k_quant = static_cast<const int8_t*>(key_quant_pool_->raw_data());
    const int8_t* v_quant = static_cast<const int8_t*>(val_quant_pool_->raw_data());
    const float* k_sc = static_cast<const float*>(key_scales_->raw_data());
    const float* v_sc = static_cast<const float*>(val_scales_->raw_data());

    int64_t token_elements = H * d;

    for (int64_t s = 0; s < num_seqs; ++s) {
        int64_t seq_id = seq_ids[s];
        auto len_it = seq_lengths_.find(seq_id);
        if (len_it == seq_lengths_.end() || len_it->second == 0) continue;

        int64_t seq_len = len_it->second;
        const auto& blk_table = block_tables_.at(seq_id);

        for (int64_t h = 0; h < H; ++h) {
            const float* q_vec = q_ptr + (s * H + h) * d;
            float* o_vec = out_ptr + (s * H + h) * d;

            std::vector<float> scores(seq_len);
            float max_s = -std::numeric_limits<float>::infinity();

            // 1. Streaming Dequantized Dot Product directly in registers
            for (int64_t t = 0; t < seq_len; ++t) {
                int64_t blk_idx = t / config_.block_size;
                int32_t blk_id = blk_table[blk_idx];
                int64_t slot = t % config_.block_size;

                int64_t offset = blk_id * (config_.block_size * token_elements) + slot * token_elements + h * d;
                int64_t scale_offset = blk_id * (config_.block_size * H) + slot * H + h;
                float s_k = k_sc[scale_offset];

                const int8_t* k_vec = k_quant + offset;

                float dot = 0.0f;
                for (int64_t dim_idx = 0; dim_idx < d; ++dim_idx) {
                    dot += q_vec[dim_idx] * (static_cast<float>(k_vec[dim_idx]) * s_k);
                }
                dot *= sc;
                scores[t] = dot;
                max_s = std::max(max_s, dot);
            }

            // 2. Softmax
            float sum_exp = 0.0f;
            for (int64_t t = 0; t < seq_len; ++t) {
                scores[t] = std::exp(scores[t] - max_s);
                sum_exp += scores[t];
            }
            float inv_sum = sum_exp > 0.0f ? (1.0f / sum_exp) : 0.0f;

            // 3. Streaming Dequantized Value Accumulation
            for (int64_t t = 0; t < seq_len; ++t) {
                float p = scores[t] * inv_sum;
                if (p <= 0.0f) continue;

                int64_t blk_idx = t / config_.block_size;
                int32_t blk_id = blk_table[blk_idx];
                int64_t slot = t % config_.block_size;

                int64_t offset = blk_id * (config_.block_size * token_elements) + slot * token_elements + h * d;
                int64_t scale_offset = blk_id * (config_.block_size * H) + slot * H + h;
                float s_v = v_sc[scale_offset];

                const int8_t* v_vec = v_quant + offset;

                for (int64_t dim_idx = 0; dim_idx < d; ++dim_idx) {
                    o_vec[dim_idx] += p * (static_cast<float>(v_vec[dim_idx]) * s_v);
                }
            }
        }
    }

    return out;
}

} // namespace transformer
} // namespace openkl
