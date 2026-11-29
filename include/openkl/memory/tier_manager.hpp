#pragma once

#include "openkl/memory/virtual_page_table.hpp"
#include <string>
#include <vector>
#include <memory>
#include <mutex>
#include <atomic>
#include <functional>

namespace openkl {
namespace memory {

struct TierStats {
    size_t ram_limit_bytes = 0;
    size_t current_ram_bytes = 0;
    size_t current_nvme_bytes = 0;
    size_t total_virtual_bytes = 0;
    uint64_t page_faults = 0;
    uint64_t evictions = 0;
    float watermark_ratio = 0.90f;
    bool auto_spill = true;
    std::string spill_path;
};

class TieredBuffer;

class SelfHealingTierManager {
public:
    static SelfHealingTierManager& instance();

    // Configuration
    void configure(size_t ram_limit_bytes,
                   bool auto_spill = true,
                   const std::string& spill_path = "/tmp/openkl_tier",
                   float watermark_ratio = 0.90f);

    void reset();

    // Allocation & Registration
    std::shared_ptr<TieredBuffer> allocate_tiered(size_t size_bytes,
                                                  size_t page_size = 2 * 1024 * 1024,
                                                  const std::string& name_hint = "");

    void register_table(std::shared_ptr<VirtualPageTable> table);
    void unregister_table(VirtualPageTable* table);

    // Fault loading & Eviction
    void* ensure_page_resident(VirtualPageTable* table, size_t page_idx);
    void evict_page(VirtualPageTable* table, size_t page_idx);
    bool evict_lru_page();

    // Check & Enforce Limits
    void check_watermark_and_evict();

    // Stats
    TierStats get_stats() const;

    static size_t parse_memory_string(const std::string& mem_str);

    ~SelfHealingTierManager();

private:
    SelfHealingTierManager();

    std::atomic<size_t> ram_limit_bytes_{16ULL * 1024ULL * 1024ULL * 1024ULL}; // Default 16GB
    std::atomic<float> watermark_ratio_{0.90f};
    std::atomic<bool> auto_spill_{true};
    std::string spill_path_{"/tmp/openkl_tier"};

    std::atomic<size_t> current_ram_bytes_{0};
    std::atomic<size_t> current_nvme_bytes_{0};
    std::atomic<uint64_t> page_faults_{0};
    std::atomic<uint64_t> evictions_{0};
    std::atomic<uint64_t> global_clock_{0};

    mutable std::recursive_mutex manager_mutex_;
    std::vector<std::weak_ptr<VirtualPageTable>> active_tables_;
};

class TieredBuffer {
public:
    TieredBuffer(std::shared_ptr<VirtualPageTable> page_table);
    ~TieredBuffer();

    size_t size() const noexcept;
    size_t page_size() const noexcept;
    size_t num_pages() const noexcept;

    std::shared_ptr<VirtualPageTable> page_table() const { return page_table_; }

    // Read and Write arbitrarily across virtual page boundaries with automatic paging
    void write(size_t byte_offset, const void* src, size_t num_bytes);
    void read(size_t byte_offset, void* dst, size_t num_bytes);

    // Page-level access
    void* access_page(size_t page_idx);

    template<typename T>
    T get(size_t element_idx) {
        T val{};
        read(element_idx * sizeof(T), &val, sizeof(T));
        return val;
    }

    template<typename T>
    void set(size_t element_idx, T val) {
        write(element_idx * sizeof(T), &val, sizeof(T));
    }

private:
    std::shared_ptr<VirtualPageTable> page_table_;
};

// Out-of-core streaming operations
double tiered_reduce_sum(TieredBuffer& buf, DataType dtype, size_t num_elements);
void tiered_elementwise_add(TieredBuffer& a, TieredBuffer& b, TieredBuffer& out, DataType dtype, size_t num_elements);
void tiered_tiled_matmul(TieredBuffer& a, TieredBuffer& b, TieredBuffer& c, size_t M, size_t K, size_t N);

} // namespace memory
} // namespace openkl
