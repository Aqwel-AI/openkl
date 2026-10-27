#include "openkl/llm/paged_radix_kv_cache.hpp"
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <iostream>

namespace openkl {
namespace llm {

PagedRadixKVCache::PagedRadixKVCache(const RadixCacheConfig& config)
    : config_(config) {
    if (config_.num_blocks <= 0 || config_.block_size <= 0) {
        throw std::invalid_argument("PagedRadixKVCache: invalid configuration dimensions");
    }

    // Allocate physical memory pools: [num_blocks, block_size, num_heads, head_dim]
    std::vector<int64_t> pool_shape = {
        config_.num_blocks,
        config_.block_size,
        config_.num_heads,
        config_.head_dim
    };

    key_pool_ = NDArray::create(pool_shape, config_.dtype, DeviceType::CPU);
    val_pool_ = NDArray::create(pool_shape, config_.dtype, DeviceType::CPU);

    // Populate free blocks
    for (int32_t b = 0; b < static_cast<int32_t>(config_.num_blocks); ++b) {
        free_block_list_.push_back(b);
        block_ref_counts_[b] = 0;
    }

    root_ = std::make_shared<RadixNode>();
    root_->last_accessed = ++current_timestamp_;
}

PagedRadixKVCache::~PagedRadixKVCache() = default;

int32_t PagedRadixKVCache::allocate_physical_block() {
    if (free_block_list_.empty()) {
        evict_lru_prefix();
    }
    if (free_block_list_.empty()) {
        throw std::runtime_error("PagedRadixKVCache: out of physical memory blocks (all blocks in active use)");
    }
    int32_t b = free_block_list_.front();
    free_block_list_.pop_front();
    block_ref_counts_[b] = 1;
    return b;
}

void PagedRadixKVCache::release_physical_block(int32_t block_id) {
    auto it = block_ref_counts_.find(block_id);
    if (it != block_ref_counts_.end()) {
        it->second--;
        if (it->second <= 0) {
            it->second = 0;
            free_block_list_.push_back(block_id);
        }
    }
}

void PagedRadixKVCache::evict_lru_prefix() {
    // DFS to find leaf node with ref_count == 0 and lowest last_accessed
    std::shared_ptr<RadixNode> best_leaf = nullptr;
    uint64_t lowest_time = UINT64_MAX;

    auto dfs = [&](auto& self, const std::shared_ptr<RadixNode>& node) -> void {
        if (!node) return;
        bool is_leaf = node->children.empty();
        if (is_leaf && node != root_ && node->ref_count == 0) {
            if (node->last_accessed < lowest_time) {
                lowest_time = node->last_accessed;
                best_leaf = node;
            }
        }
        for (auto& pair : node->children) {
            self(self, pair.second);
        }
    };

    dfs(dfs, root_);

    if (best_leaf) {
        // Free physical blocks of best_leaf
        for (int32_t b : best_leaf->block_ids) {
            release_physical_block(b);
        }
        best_leaf->block_ids.clear();

        // Detach from parent
        auto p = best_leaf->parent.lock();
        if (p) {
            for (auto it = p->children.begin(); it != p->children.end(); ++it) {
                if (it->second == best_leaf) {
                    p->children.erase(it);
                    break;
                }
            }
        }
        stats_.evictions++;
    }
}

PrefixMatchResult PagedRadixKVCache::match_prefix(const std::vector<int32_t>& tokens) {
    auto t_start = std::chrono::high_resolution_clock::now();
    PrefixMatchResult res;

    std::shared_ptr<RadixNode> curr = root_;
    size_t token_idx = 0;
    size_t b_size = static_cast<size_t>(config_.block_size);

    while (curr && (token_idx + b_size) <= tokens.size()) {
        int32_t first_t = tokens[token_idx];
        auto it = curr->children.find(first_t);
        if (it == curr->children.end()) {
            break;
        }

        auto child = it->second;
        const auto& slice = child->token_slice;

        // Check if slice matches exactly
        if (slice.size() != b_size) {
            break;
        }

        bool match = true;
        for (size_t i = 0; i < b_size; ++i) {
            if (tokens[token_idx + i] != slice[i]) {
                match = false;
                break;
            }
        }

        if (match) {
            token_idx += b_size;
            res.matched_tokens += b_size;
            for (int32_t b : child->block_ids) {
                res.physical_block_ids.push_back(b);
            }
            child->last_accessed = ++current_timestamp_;
            curr = child;
        } else {
            break;
        }
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double ns = std::chrono::duration<double, std::nano>(t_end - t_start).count();
    stats_.avg_match_latency_ns = (stats_.avg_match_latency_ns * 0.9) + (ns * 0.1);

    return res;
}

uint64_t PagedRadixKVCache::register_prompt(const std::vector<int32_t>& prompt_tokens) {
    std::lock_guard<std::mutex> lock(mutex_);
    stats_.total_requests++;

    uint64_t req_id = next_request_id_++;
    RequestState state;
    state.all_tokens = prompt_tokens;
    state.seq_len = prompt_tokens.size();

    size_t b_size = static_cast<size_t>(config_.block_size);
    size_t num_full_blocks = prompt_tokens.size() / b_size;
    size_t rem = prompt_tokens.size() % b_size;

    std::shared_ptr<RadixNode> curr = root_;
    size_t blk_idx = 0;
    int64_t matched_tokens_count = 0;

    // 1. Traverse and match existing blocks
    while (blk_idx < num_full_blocks) {
        size_t offset = blk_idx * b_size;
        int32_t first_t = prompt_tokens[offset];
        auto it = curr->children.find(first_t);
        if (it == curr->children.end()) {
            break;
        }

        auto child = it->second;
        if (child->token_slice.size() != b_size) {
            break;
        }

        bool match = true;
        for (size_t i = 0; i < b_size; ++i) {
            if (prompt_tokens[offset + i] != child->token_slice[i]) {
                match = false;
                break;
            }
        }

        if (match) {
            child->ref_count++;
            child->last_accessed = ++current_timestamp_;
            for (int32_t b : child->block_ids) {
                state.block_table.push_back(b);
            }
            state.matched_nodes.push_back(child);
            matched_tokens_count += b_size;
            curr = child;
            blk_idx++;
        } else {
            break;
        }
    }

    if (matched_tokens_count > 0) {
        stats_.prefix_hits++;
        stats_.total_tokens_saved += matched_tokens_count;
    } else {
        stats_.prefix_misses++;
    }

    // 2. Allocate and insert missing full blocks into Radix Tree
    while (blk_idx < num_full_blocks) {
        size_t offset = blk_idx * b_size;
        int32_t new_b = allocate_physical_block();
        state.block_table.push_back(new_b);

        auto new_node = std::make_shared<RadixNode>();
        new_node->token_slice.assign(
            prompt_tokens.begin() + offset,
            prompt_tokens.begin() + offset + b_size
        );
        new_node->block_ids.push_back(new_b);
        new_node->ref_count = 1;
        new_node->last_accessed = ++current_timestamp_;
        new_node->parent = curr;

        int32_t first_t = new_node->token_slice.front();
        curr->children[first_t] = new_node;
        state.matched_nodes.push_back(new_node);

        curr = new_node;
        blk_idx++;
    }

    // 3. If there is a partial block remainder at the tail of the prompt
    if (rem > 0) {
        size_t offset = num_full_blocks * b_size;
        int32_t tail_b = allocate_physical_block();
        state.block_table.push_back(tail_b);

        auto tail_node = std::make_shared<RadixNode>();
        tail_node->token_slice.assign(
            prompt_tokens.begin() + offset,
            prompt_tokens.end()
        );
        tail_node->block_ids.push_back(tail_b);
        tail_node->ref_count = 1;
        tail_node->last_accessed = ++current_timestamp_;
        tail_node->parent = curr;

        int32_t first_t = tail_node->token_slice.front();
        curr->children[first_t] = tail_node;
        state.matched_nodes.push_back(tail_node);
    }

    active_requests_[req_id] = state;
    return req_id;
}

void PagedRadixKVCache::append_token(
    uint64_t request_id, int32_t token, const NDArray& k_token, const NDArray& v_token) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = active_requests_.find(request_id);
    if (it == active_requests_.end()) {
        throw std::runtime_error("PagedRadixKVCache::append_token: invalid request_id");
    }

    RequestState& state = it->second;
    int64_t current_len = state.seq_len;
    int64_t offset_in_block = current_len % config_.block_size;

    int32_t block_id = -1;
    if (offset_in_block == 0 || state.block_table.empty()) {
        block_id = allocate_physical_block();
        state.block_table.push_back(block_id);
    } else {
        block_id = state.block_table.back();
    }

    state.all_tokens.push_back(token);
    state.seq_len++;

    // Copy K and V activations into physical pool
    size_t head_elements = static_cast<size_t>(config_.num_heads) * config_.head_dim;
    size_t byte_size = head_elements * data_type_size(config_.dtype);

    size_t block_stride = static_cast<size_t>(config_.block_size) * head_elements;
    size_t pool_offset = (static_cast<size_t>(block_id) * block_stride +
                          static_cast<size_t>(offset_in_block) * head_elements) * data_type_size(config_.dtype);

    char* k_dst = reinterpret_cast<char*>(key_pool_->raw_data()) + pool_offset;
    char* v_dst = reinterpret_cast<char*>(val_pool_->raw_data()) + pool_offset;

    std::memcpy(k_dst, k_token.raw_data(), std::min(byte_size, static_cast<size_t>(k_token.nbytes())));
    std::memcpy(v_dst, v_token.raw_data(), std::min(byte_size, static_cast<size_t>(v_token.nbytes())));
}

void PagedRadixKVCache::append_kv_block(
    uint64_t request_id, const std::vector<int32_t>& tokens, const NDArray& k_block, const NDArray& v_block) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = active_requests_.find(request_id);
    if (it == active_requests_.end()) {
        throw std::runtime_error("PagedRadixKVCache::append_kv_block: invalid request_id");
    }

    RequestState& state = it->second;
    int32_t b = allocate_physical_block();
    state.block_table.push_back(b);
    for (int32_t t : tokens) {
        state.all_tokens.push_back(t);
    }
    state.seq_len += tokens.size();

    size_t block_bytes = static_cast<size_t>(config_.block_size) * config_.num_heads * config_.head_dim * data_type_size(config_.dtype);
    size_t pool_offset = static_cast<size_t>(b) * block_bytes;

    char* k_dst = reinterpret_cast<char*>(key_pool_->raw_data()) + pool_offset;
    char* v_dst = reinterpret_cast<char*>(val_pool_->raw_data()) + pool_offset;

    std::memcpy(k_dst, k_block.raw_data(), std::min(block_bytes, static_cast<size_t>(k_block.nbytes())));
    std::memcpy(v_dst, v_block.raw_data(), std::min(block_bytes, static_cast<size_t>(v_block.nbytes())));
}

void PagedRadixKVCache::free_request(uint64_t request_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = active_requests_.find(request_id);
    if (it != active_requests_.end()) {
        for (auto& node : it->second.matched_nodes) {
            if (node) {
                node->ref_count--;
                if (node->ref_count < 0) node->ref_count = 0;
                node->last_accessed = ++current_timestamp_;
            }
        }
        active_requests_.erase(it);
    }
}

std::vector<int32_t> PagedRadixKVCache::get_block_table(uint64_t request_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = active_requests_.find(request_id);
    if (it != active_requests_.end()) {
        return it->second.block_table;
    }
    return {};
}

int64_t PagedRadixKVCache::get_seq_length(uint64_t request_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = active_requests_.find(request_id);
    if (it != active_requests_.end()) {
        return it->second.seq_len;
    }
    return 0;
}

int64_t PagedRadixKVCache::free_blocks() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return static_cast<int64_t>(free_block_list_.size());
}

RadixCacheStats PagedRadixKVCache::get_stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    stats_.free_blocks = free_block_list_.size();
    stats_.allocated_blocks = config_.num_blocks - stats_.free_blocks;
    if (stats_.total_requests > 0) {
        stats_.memory_saved_ratio = static_cast<double>(stats_.total_tokens_saved) /
                                    (static_cast<double>(stats_.total_tokens_saved + stats_.allocated_blocks * config_.block_size) + 1e-6);
    }
    return stats_;
}

void PagedRadixKVCache::reset_stats() {
    std::lock_guard<std::mutex> lock(mutex_);
    stats_ = RadixCacheStats();
}

} // namespace llm
} // namespace openkl
