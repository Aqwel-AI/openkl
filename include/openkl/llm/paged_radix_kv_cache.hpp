#pragma once

#include "openkl/core/types.hpp"
#include "openkl/compute/ndarray.hpp"
#include <vector>
#include <memory>
#include <unordered_map>
#include <deque>
#include <mutex>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>

namespace openkl {
namespace llm {

struct RadixCacheConfig {
    int64_t num_blocks = 1024;    // Total pool of physical memory blocks
    int64_t block_size = 16;      // Number of tokens per block
    int64_t num_heads = 32;       // Attention heads
    int64_t head_dim = 64;        // Dimension per head
    DataType dtype = DataType::Float32;
};

struct PrefixMatchResult {
    int64_t matched_tokens = 0;
    std::vector<int32_t> physical_block_ids;
};

struct RadixCacheStats {
    uint64_t total_requests = 0;
    uint64_t prefix_hits = 0;
    uint64_t prefix_misses = 0;
    uint64_t total_tokens_saved = 0;
    uint64_t evictions = 0;
    int64_t allocated_blocks = 0;
    int64_t free_blocks = 0;
    double memory_saved_ratio = 0.0;
    double avg_match_latency_ns = 0.0;
};

// Node in the Radix Tree
struct RadixNode {
    std::vector<int32_t> token_slice; // Sequence of tokens represented by this edge
    std::vector<int32_t> block_ids;   // Physical blocks holding KV for this segment
    std::unordered_map<int32_t, std::shared_ptr<RadixNode>> children;
    std::weak_ptr<RadixNode> parent;
    int32_t ref_count = 0;            // Active requests using this node
    uint64_t last_accessed = 0;       // Monotonic timestamp for LRU eviction
};

class PagedRadixKVCache {
public:
    explicit PagedRadixKVCache(const RadixCacheConfig& config = {});
    ~PagedRadixKVCache();

    // Sequence lifecycle with Radix Prefix Matching
    // Matches prompt tokens in Radix Tree, reuses existing blocks, and allocates missing blocks
    uint64_t register_prompt(const std::vector<int32_t>& prompt_tokens);

    // Prefix matching query without allocation
    PrefixMatchResult match_prefix(const std::vector<int32_t>& tokens);

    // Append a single decoded token to an active request
    void append_token(uint64_t request_id, int32_t token, const NDArray& k_token, const NDArray& v_token);

    // Append prefilled tokens
    void append_kv_block(uint64_t request_id, const std::vector<int32_t>& tokens, const NDArray& k_block, const NDArray& v_block);

    // Complete/free a request (decrements active reference counts, moves blocks to cache with LRU)
    void free_request(uint64_t request_id);

    // Translation table query
    std::vector<int32_t> get_block_table(uint64_t request_id) const;
    int64_t get_seq_length(uint64_t request_id) const;

    // Direct access to physical memory pools
    std::shared_ptr<NDArray> key_pool() const { return key_pool_; }
    std::shared_ptr<NDArray> val_pool() const { return val_pool_; }

    // Configuration queries
    int64_t total_blocks() const { return config_.num_blocks; }
    int64_t free_blocks() const;
    int64_t block_size() const { return config_.block_size; }
    int64_t num_heads() const { return config_.num_heads; }
    int64_t head_dim() const { return config_.head_dim; }

    // Cache Telemetry
    RadixCacheStats get_stats() const;
    void reset_stats();

private:
    int32_t allocate_physical_block();
    void release_physical_block(int32_t block_id);
    void evict_lru_prefix();

    RadixCacheConfig config_;
    std::shared_ptr<NDArray> key_pool_;
    std::shared_ptr<NDArray> val_pool_;

    std::deque<int32_t> free_block_list_;
    std::unordered_map<int32_t, int32_t> block_ref_counts_;
    std::shared_ptr<RadixNode> root_;

    // Request tracking
    struct RequestState {
        std::vector<int32_t> all_tokens;
        std::vector<int32_t> block_table;
        int64_t seq_len = 0;
        std::vector<std::shared_ptr<RadixNode>> matched_nodes;
    };
    std::unordered_map<uint64_t, RequestState> active_requests_;
    uint64_t next_request_id_ = 1;
    uint64_t current_timestamp_ = 0;

    mutable std::mutex mutex_;
    mutable RadixCacheStats stats_;
};

} // namespace llm
} // namespace openkl
