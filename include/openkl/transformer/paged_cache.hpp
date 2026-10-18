#pragma once

#include "openkl/compute/ndarray.hpp"
#include <memory>
#include <string>
#include <vector>
#include <unordered_map>
#include <deque>

namespace openkl {
namespace transformer {

// Phase 243: Configuration for Paged Virtual Memory KV-Cache
struct PagedCacheConfig {
    int64_t num_blocks = 512;   // Total pool of physical memory blocks
    int64_t block_size = 16;    // Number of tokens per block
    int64_t num_heads = 32;     // Number of attention heads
    int64_t head_dim = 64;      // Dimension per head
    DataType dtype = DataType::Float32;
};

// Phase 244: Quantization mode for KV Cache
enum class CacheQuantMode {
    None,       // Full precision Float32
    INT8,       // 8-bit integer symmetric quantization with per-token scale
    FP8_E4M3,   // 8-bit floating point OCP E4M3
    FP8_E5M2    // 8-bit floating point OCP E5M2
};

/**
 * Phase 243: Paged Virtual Memory Key-Value Cache Manager.
 *
 * Divides physical KV memory into discrete blocks (e.g., 16 tokens).
 * Maps variable-length sequences to non-contiguous physical blocks using a BlockTable.
 * Supports token append, sequence allocation, deallocation, forking (prefix caching / COW),
 * and high-throughput paged decode FlashAttention.
 */
class PagedKVCache {
public:
    explicit PagedKVCache(const PagedCacheConfig& config);
    virtual ~PagedKVCache() = default;

    // Sequence lifecycle
    int64_t create_sequence();
    void free_sequence(int64_t seq_id);
    int64_t fork_sequence(int64_t parent_seq_id); // Zero-copy prompt / prefix sharing

    // Append operations
    void append_token(int64_t seq_id, const NDArray& key_token, const NDArray& val_token);
    void append_sequence(int64_t seq_id, const NDArray& keys, const NDArray& values);

    // Queries
    int64_t get_seq_length(int64_t seq_id) const;
    std::vector<int32_t> get_block_table(int64_t seq_id) const;
    int64_t num_free_blocks() const;
    int64_t total_blocks() const { return config_.num_blocks; }
    int64_t block_size() const { return config_.block_size; }
    int64_t num_heads() const { return config_.num_heads; }
    int64_t head_dim() const { return config_.head_dim; }

    // Physical pools
    std::shared_ptr<NDArray> key_pool() const { return key_pool_; }
    std::shared_ptr<NDArray> val_pool() const { return val_pool_; }

    /**
     * Phase 243: Paged Decode Attention Kernel.
     * Computes multi-query decode attention (seq_len_q = 1) across sharded physical blocks.
     *
     * @param query Query tensor of shape [num_seqs, num_heads, head_dim]
     * @param seq_ids List of active sequence IDs
     * @param scale Softmax scale factor (<= 0 for 1/sqrt(head_dim))
     * @return Output tensor of shape [num_seqs, num_heads, head_dim]
     */
    std::shared_ptr<NDArray> paged_attention_decode(
        const NDArray& query,
        const std::vector<int64_t>& seq_ids,
        float scale = 0.0f
    );

protected:
    PagedCacheConfig config_;
    std::shared_ptr<NDArray> key_pool_; // Shape: [num_blocks, block_size, num_heads, head_dim]
    std::shared_ptr<NDArray> val_pool_; // Shape: [num_blocks, block_size, num_heads, head_dim]

    std::deque<int32_t> free_blocks_;
    std::unordered_map<int64_t, std::vector<int32_t>> block_tables_;
    std::unordered_map<int64_t, int64_t> seq_lengths_;
    std::unordered_map<int32_t, int32_t> block_ref_counts_;
    int64_t next_seq_id_ = 1;

    int32_t allocate_block();
    void release_block(int32_t block_id);
};

/**
 * Phase 244: Quantized Paged KV Cache (INT8 / FP8) with Streaming Dequantization.
 * Compresses physical Key-Value pools to 8-bit integers or floats,
 * maintaining dynamic per-token/per-head scaling factors.
 * Reduces memory footprint by 50%–75% for long-context generation.
 */
class QuantizedPagedKVCache : public PagedKVCache {
public:
    QuantizedPagedKVCache(const PagedCacheConfig& config, CacheQuantMode quant_mode = CacheQuantMode::INT8);

    CacheQuantMode quant_mode() const { return quant_mode_; }
    double compression_ratio() const;

    // Quantized append operations
    void append_token_quantized(int64_t seq_id, const NDArray& key_token, const NDArray& val_token);

    /**
     * Phase 244: Streaming Dequantized Paged Decode Attention.
     * Fetches INT8/FP8 quantized weights directly into CPU vector registers,
     * performs fused scale-and-dot product without global memory dequantization.
     */
    std::shared_ptr<NDArray> paged_attention_decode_quantized(
        const NDArray& query,
        const std::vector<int64_t>& seq_ids,
        float scale = 0.0f
    );

    std::shared_ptr<NDArray> key_scales() const { return key_scales_; }
    std::shared_ptr<NDArray> val_scales() const { return val_scales_; }

private:
    CacheQuantMode quant_mode_;
    std::shared_ptr<NDArray> key_quant_pool_; // Shape: [num_blocks, block_size, num_heads, head_dim] (uint8/int8)
    std::shared_ptr<NDArray> val_quant_pool_; // Shape: [num_blocks, block_size, num_heads, head_dim] (uint8/int8)
    std::shared_ptr<NDArray> key_scales_;     // Shape: [num_blocks, block_size, num_heads] (float32)
    std::shared_ptr<NDArray> val_scales_;     // Shape: [num_blocks, block_size, num_heads] (float32)
};

} // namespace transformer
} // namespace openkl
