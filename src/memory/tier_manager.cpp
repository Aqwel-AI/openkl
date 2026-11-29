#include "openkl/memory/tier_manager.hpp"
#include <unistd.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <cstring>
#include <cstdlib>
#include <stdexcept>
#include <algorithm>
#include <cctype>
#include <limits>
#include <filesystem>

namespace openkl {
namespace memory {

SelfHealingTierManager& SelfHealingTierManager::instance() {
    static SelfHealingTierManager inst;
    return inst;
}

SelfHealingTierManager::SelfHealingTierManager() {
    // Default 16GB limit, 90% watermark
    ram_limit_bytes_ = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    watermark_ratio_ = 0.90f;
    auto_spill_ = true;
    spill_path_ = "/tmp/openkl_tier";
}

SelfHealingTierManager::~SelfHealingTierManager() {
    reset();
}

void SelfHealingTierManager::configure(size_t ram_limit_bytes,
                                       bool auto_spill,
                                       const std::string& spill_path,
                                       float watermark_ratio) {
    std::lock_guard<std::recursive_mutex> lock(manager_mutex_);
    ram_limit_bytes_ = ram_limit_bytes;
    auto_spill_ = auto_spill;
    spill_path_ = spill_path.empty() ? "/tmp/openkl_tier" : spill_path;
    watermark_ratio_ = (watermark_ratio > 0.0f && watermark_ratio <= 1.0f) ? watermark_ratio : 0.90f;

    std::error_code ec;
    std::filesystem::create_directories(spill_path_, ec);
}

void SelfHealingTierManager::reset() {
    std::lock_guard<std::recursive_mutex> lock(manager_mutex_);
    active_tables_.clear();
    current_ram_bytes_ = 0;
    current_nvme_bytes_ = 0;
    page_faults_ = 0;
    evictions_ = 0;
    global_clock_ = 0;
}

size_t SelfHealingTierManager::parse_memory_string(const std::string& mem_str) {
    if (mem_str.empty()) return 0;

    std::string s = mem_str;
    // Trim whitespace
    s.erase(0, s.find_first_not_of(" \t\n\r"));
    s.erase(s.find_last_not_of(" \t\n\r") + 1);

    size_t unit_idx = 0;
    while (unit_idx < s.size() && (std::isdigit(s[unit_idx]) || s[unit_idx] == '.')) {
        unit_idx++;
    }

    double val = std::stod(s.substr(0, unit_idx));
    std::string unit = s.substr(unit_idx);
    for (char& c : unit) c = static_cast<char>(std::toupper(c));

    size_t multiplier = 1;
    if (unit == "B" || unit.empty()) {
        multiplier = 1;
    } else if (unit == "KB" || unit == "K") {
        multiplier = 1024ULL;
    } else if (unit == "MB" || unit == "M") {
        multiplier = 1024ULL * 1024ULL;
    } else if (unit == "GB" || unit == "G") {
        multiplier = 1024ULL * 1024ULL * 1024ULL;
    } else if (unit == "TB" || unit == "T") {
        multiplier = 1024ULL * 1024ULL * 1024ULL * 1024ULL;
    }

    return static_cast<size_t>(val * static_cast<double>(multiplier));
}

std::shared_ptr<TieredBuffer> SelfHealingTierManager::allocate_tiered(size_t size_bytes,
                                                                      size_t page_size,
                                                                      const std::string& name_hint) {
    std::string path;
    {
        std::lock_guard<std::recursive_mutex> lock(manager_mutex_);
        static std::atomic<uint64_t> counter{0};
        std::error_code ec;
        std::filesystem::create_directories(spill_path_, ec);
        std::string hint = name_hint.empty() ? "buffer" : name_hint;
        path = spill_path_ + "/openkl_tier_" + hint + "_" + std::to_string(counter++) + ".bin";
    }

    auto table = std::make_shared<VirtualPageTable>(size_bytes, page_size, path);
    register_table(table);
    return std::make_shared<TieredBuffer>(table);
}

void SelfHealingTierManager::register_table(std::shared_ptr<VirtualPageTable> table) {
    std::lock_guard<std::recursive_mutex> lock(manager_mutex_);
    active_tables_.push_back(table);
}

void SelfHealingTierManager::unregister_table(VirtualPageTable* table) {
    std::lock_guard<std::recursive_mutex> lock(manager_mutex_);
    active_tables_.erase(
        std::remove_if(active_tables_.begin(), active_tables_.end(),
                       [table](const std::weak_ptr<VirtualPageTable>& wptr) {
                           auto sptr = wptr.lock();
                           return !sptr || sptr.get() == table;
                       }),
        active_tables_.end()
    );
}

void* SelfHealingTierManager::ensure_page_resident(VirtualPageTable* table, size_t page_idx) {
    if (!table) return nullptr;

    // Fast check: is page already resident in RAM?
    {
        std::lock_guard<std::recursive_mutex> t_lock(table->table_mutex());
        VirtualPage& page = table->get_page(page_idx);
        uint64_t now = ++global_clock_;
        page.last_access_timestamp = now;

        if (page.state == PageState::InRAM && page.host_ptr != nullptr) {
            return page.host_ptr;
        }
    }

    // Need to allocate physical memory and load data: check watermark without holding table lock
    check_watermark_and_evict();

    std::lock_guard<std::recursive_mutex> t_lock(table->table_mutex());
    VirtualPage& page = table->get_page(page_idx);
    if (page.state == PageState::InRAM && page.host_ptr != nullptr) {
        return page.host_ptr;
    }

    void* mem = nullptr;
    if (::posix_memalign(&mem, 64, page.size_bytes) != 0) {
        throw std::bad_alloc();
    }

    if (page.state == PageState::InNVMe) {
        ssize_t bytes_read = ::pread(table->file_descriptor(), mem, page.size_bytes, page.file_offset);
        if (bytes_read < 0) {
            std::free(mem);
            throw std::runtime_error("Failed to read page from NVMe backing store at offset " + std::to_string(page.file_offset));
        }
        if (current_nvme_bytes_ >= page.size_bytes) {
            current_nvme_bytes_ -= page.size_bytes;
        } else {
            current_nvme_bytes_ = 0;
        }
    } else {
        std::memset(mem, 0, page.size_bytes);
    }

    page.host_ptr = mem;
    page.state = PageState::InRAM;
    current_ram_bytes_ += page.size_bytes;
    page_faults_++;

    return page.host_ptr;
}

void SelfHealingTierManager::evict_page(VirtualPageTable* table, size_t page_idx) {
    if (!table) return;

    std::lock_guard<std::recursive_mutex> t_lock(table->table_mutex());
    VirtualPage& page = table->get_page(page_idx);

    if (page.state != PageState::InRAM || page.host_ptr == nullptr) {
        return;
    }

    // Write back to disk if dirty or if never saved
    if (page.is_dirty || page.state != PageState::InNVMe) {
        ssize_t bytes_written = ::pwrite(table->file_descriptor(), page.host_ptr, page.size_bytes, page.file_offset);
        if (bytes_written < 0) {
            throw std::runtime_error("Failed to write page to NVMe backing store at offset " + std::to_string(page.file_offset));
        }
        page.is_dirty = false;
    }

    std::free(page.host_ptr);
    page.host_ptr = nullptr;
    page.state = PageState::InNVMe;

    if (current_ram_bytes_ >= page.size_bytes) {
        current_ram_bytes_ -= page.size_bytes;
    } else {
        current_ram_bytes_ = 0;
    }
    current_nvme_bytes_ += page.size_bytes;
    evictions_++;
}

bool SelfHealingTierManager::evict_lru_page() {
    std::shared_ptr<VirtualPageTable> victim_table = nullptr;
    size_t victim_page_idx = 0;
    uint64_t oldest_ts = std::numeric_limits<uint64_t>::max();

    {
        std::lock_guard<std::recursive_mutex> lock(manager_mutex_);
        for (auto it = active_tables_.begin(); it != active_tables_.end();) {
            auto table = it->lock();
            if (!table) {
                it = active_tables_.erase(it);
                continue;
            }

            std::lock_guard<std::recursive_mutex> t_lock(table->table_mutex());
            for (size_t p = 0; p < table->num_pages(); ++p) {
                const auto& page = table->get_page(p);
                if (page.state == PageState::InRAM && page.host_ptr != nullptr) {
                    if (page.last_access_timestamp < oldest_ts) {
                        oldest_ts = page.last_access_timestamp;
                        victim_table = table;
                        victim_page_idx = p;
                    }
                }
            }
            ++it;
        }
    }

    if (victim_table) {
        evict_page(victim_table.get(), victim_page_idx);
        return true;
    }

    return false;
}

void SelfHealingTierManager::check_watermark_and_evict() {
    if (!auto_spill_) return;

    size_t limit = ram_limit_bytes_.load();
    float ratio = watermark_ratio_.load();
    size_t threshold = static_cast<size_t>(static_cast<double>(limit) * ratio);

    while (current_ram_bytes_.load() >= threshold) {
        if (!evict_lru_page()) {
            break; // No more pages can be evicted
        }
    }
}

TierStats SelfHealingTierManager::get_stats() const {
    TierStats stats;
    stats.ram_limit_bytes = ram_limit_bytes_.load();
    stats.current_ram_bytes = current_ram_bytes_.load();
    stats.current_nvme_bytes = current_nvme_bytes_.load();
    stats.page_faults = page_faults_.load();
    stats.evictions = evictions_.load();
    stats.watermark_ratio = watermark_ratio_.load();
    stats.auto_spill = auto_spill_.load();
    stats.spill_path = spill_path_;

    size_t total_virt = 0;
    {
        std::lock_guard<std::recursive_mutex> lock(manager_mutex_);
        for (const auto& wptr : active_tables_) {
            if (auto tbl = wptr.lock()) {
                total_virt += tbl->total_size_bytes();
            }
        }
    }
    stats.total_virtual_bytes = total_virt;
    return stats;
}

// ==============================================================================
// TieredBuffer Implementation
// ==============================================================================

TieredBuffer::TieredBuffer(std::shared_ptr<VirtualPageTable> page_table)
    : page_table_(std::move(page_table)) {}

TieredBuffer::~TieredBuffer() {
    if (page_table_) {
        SelfHealingTierManager::instance().unregister_table(page_table_.get());
    }
}

size_t TieredBuffer::size() const noexcept {
    return page_table_ ? page_table_->total_size_bytes() : 0;
}

size_t TieredBuffer::page_size() const noexcept {
    return page_table_ ? page_table_->page_size() : 0;
}

size_t TieredBuffer::num_pages() const noexcept {
    return page_table_ ? page_table_->num_pages() : 0;
}

void* TieredBuffer::access_page(size_t page_idx) {
    if (!page_table_) return nullptr;
    return SelfHealingTierManager::instance().ensure_page_resident(page_table_.get(), page_idx);
}

void TieredBuffer::write(size_t byte_offset, const void* src, size_t num_bytes) {
    if (!page_table_ || num_bytes == 0) return;
    if (byte_offset + num_bytes > page_table_->total_size_bytes()) {
        throw std::out_of_range("TieredBuffer write out of range");
    }

    const uint8_t* src_bytes = static_cast<const uint8_t*>(src);
    size_t psize = page_table_->page_size();
    size_t bytes_written = 0;

    while (bytes_written < num_bytes) {
        size_t current_pos = byte_offset + bytes_written;
        size_t p_idx = current_pos / psize;
        size_t offset_in_p = current_pos % psize;
        size_t chunk = std::min(num_bytes - bytes_written, psize - offset_in_p);

        void* page_ptr = access_page(p_idx);
        std::memcpy(static_cast<uint8_t*>(page_ptr) + offset_in_p, src_bytes + bytes_written, chunk);
        page_table_->mark_dirty(p_idx);

        bytes_written += chunk;
    }
}

void TieredBuffer::read(size_t byte_offset, void* dst, size_t num_bytes) {
    if (!page_table_ || num_bytes == 0) return;
    if (byte_offset + num_bytes > page_table_->total_size_bytes()) {
        throw std::out_of_range("TieredBuffer read out of range");
    }

    uint8_t* dst_bytes = static_cast<uint8_t*>(dst);
    size_t psize = page_table_->page_size();
    size_t bytes_read = 0;

    while (bytes_read < num_bytes) {
        size_t current_pos = byte_offset + bytes_read;
        size_t p_idx = current_pos / psize;
        size_t offset_in_p = current_pos % psize;
        size_t chunk = std::min(num_bytes - bytes_read, psize - offset_in_p);

        void* page_ptr = access_page(p_idx);
        std::memcpy(dst_bytes + bytes_read, static_cast<const uint8_t*>(page_ptr) + offset_in_p, chunk);

        bytes_read += chunk;
    }
}

// ==============================================================================
// Out-of-Core Streaming Algorithms
// ==============================================================================

double tiered_reduce_sum(TieredBuffer& buf, DataType dtype, size_t num_elements) {
    double total = 0.0;
    size_t elem_size = (dtype == DataType::Float64 || dtype == DataType::Int64) ? 8 : 4;
    size_t total_bytes = num_elements * elem_size;
    size_t psize = buf.page_size();
    size_t num_pages = buf.num_pages();

    for (size_t p = 0; p < num_pages; ++p) {
        size_t p_byte_start = p * psize;
        if (p_byte_start >= total_bytes) break;
        size_t p_bytes = std::min(psize, total_bytes - p_byte_start);
        size_t p_elems = p_bytes / elem_size;

        void* ptr = buf.access_page(p);
        if (dtype == DataType::Float32) {
            const float* fptr = static_cast<const float*>(ptr);
            for (size_t i = 0; i < p_elems; ++i) {
                total += fptr[i];
            }
        } else if (dtype == DataType::Float64) {
            const double* dptr = static_cast<const double*>(ptr);
            for (size_t i = 0; i < p_elems; ++i) {
                total += dptr[i];
            }
        } else if (dtype == DataType::Int32) {
            const int32_t* iptr = static_cast<const int32_t*>(ptr);
            for (size_t i = 0; i < p_elems; ++i) {
                total += iptr[i];
            }
        }
    }
    return total;
}

void tiered_elementwise_add(TieredBuffer& a, TieredBuffer& b, TieredBuffer& out, DataType dtype, size_t num_elements) {
    size_t elem_size = (dtype == DataType::Float64 || dtype == DataType::Int64) ? 8 : 4;
    size_t total_bytes = num_elements * elem_size;
    size_t psize = out.page_size();
    size_t num_pages = out.num_pages();

    for (size_t p = 0; p < num_pages; ++p) {
        size_t p_byte_start = p * psize;
        if (p_byte_start >= total_bytes) break;
        size_t p_bytes = std::min(psize, total_bytes - p_byte_start);
        size_t p_elems = p_bytes / elem_size;

        const void* ptr_a = a.access_page(p);
        const void* ptr_b = b.access_page(p);
        void* ptr_out = out.access_page(p);

        if (dtype == DataType::Float32) {
            const float* fa = static_cast<const float*>(ptr_a);
            const float* fb = static_cast<const float*>(ptr_b);
            float* fo = static_cast<float*>(ptr_out);
            for (size_t i = 0; i < p_elems; ++i) {
                fo[i] = fa[i] + fb[i];
            }
        } else if (dtype == DataType::Float64) {
            const double* da = static_cast<const double*>(ptr_a);
            const double* db = static_cast<const double*>(ptr_b);
            double* do_ptr = static_cast<double*>(ptr_out);
            for (size_t i = 0; i < p_elems; ++i) {
                do_ptr[i] = da[i] + db[i];
            }
        }
        out.page_table()->mark_dirty(p);
    }
}

void tiered_tiled_matmul(TieredBuffer& a, TieredBuffer& b, TieredBuffer& c, size_t M, size_t K, size_t N) {
    // Tiled out-of-core float32 matrix multiplication: C [M x N] = A [M x K] * B [K x N]
    // Uses 64x64 tiles so that each tile fits comfortably within page boundaries
    constexpr size_t TILE = 64;

    std::vector<float> tile_a(TILE * TILE, 0.0f);
    std::vector<float> tile_b(TILE * TILE, 0.0f);
    std::vector<float> tile_c(TILE * TILE, 0.0f);

    for (size_t i0 = 0; i0 < M; i0 += TILE) {
        size_t i_len = std::min(TILE, M - i0);
        for (size_t j0 = 0; j0 < N; j0 += TILE) {
            size_t j_len = std::min(TILE, N - j0);

            // Read existing C tile
            for (size_t ii = 0; ii < i_len; ++ii) {
                size_t c_offset = ((i0 + ii) * N + j0) * sizeof(float);
                c.read(c_offset, &tile_c[ii * TILE], j_len * sizeof(float));
            }

            for (size_t k0 = 0; k0 < K; k0 += TILE) {
                size_t k_len = std::min(TILE, K - k0);

                // Read A tile [i_len x k_len]
                for (size_t ii = 0; ii < i_len; ++ii) {
                    size_t a_offset = ((i0 + ii) * K + k0) * sizeof(float);
                    a.read(a_offset, &tile_a[ii * TILE], k_len * sizeof(float));
                }

                // Read B tile [k_len x j_len]
                for (size_t kk = 0; kk < k_len; ++kk) {
                    size_t b_offset = ((k0 + kk) * N + j0) * sizeof(float);
                    b.read(b_offset, &tile_b[kk * TILE], j_len * sizeof(float));
                }

                // Micro-GEMM on tile
                for (size_t ii = 0; ii < i_len; ++ii) {
                    for (size_t kk = 0; kk < k_len; ++kk) {
                        float a_val = tile_a[ii * TILE + kk];
                        for (size_t jj = 0; jj < j_len; ++jj) {
                            tile_c[ii * TILE + jj] += a_val * tile_b[kk * TILE + jj];
                        }
                    }
                }
            }

            // Write back updated C tile
            for (size_t ii = 0; ii < i_len; ++ii) {
                size_t c_offset = ((i0 + ii) * N + j0) * sizeof(float);
                c.write(c_offset, &tile_c[ii * TILE], j_len * sizeof(float));
            }
        }
    }
}

} // namespace memory
} // namespace openkl
