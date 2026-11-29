#pragma once

#include "openkl/core/types.hpp"
#include <cstddef>
#include <cstdint>
#include <vector>
#include <string>
#include <memory>
#include <mutex>
#include <atomic>

namespace openkl {
namespace memory {

enum class PageState : uint8_t {
    Unallocated = 0,
    InRAM = 1,
    InNVMe = 2,
    Evacuating = 3,
    FaultLoading = 4
};

struct VirtualPage {
    size_t page_id = 0;
    size_t offset_in_buffer = 0;
    size_t size_bytes = 0;
    PageState state = PageState::Unallocated;
    uint64_t last_access_timestamp = 0;
    void* host_ptr = nullptr;
    int64_t file_offset = -1;
    bool is_dirty = false;
};

class VirtualPageTable {
public:
    VirtualPageTable(size_t total_size_bytes,
                     size_t page_size = 2 * 1024 * 1024,
                     const std::string& backing_filepath = "");
    ~VirtualPageTable();

    VirtualPageTable(const VirtualPageTable&) = delete;
    VirtualPageTable& operator=(const VirtualPageTable&) = delete;

    size_t total_size_bytes() const noexcept { return total_size_bytes_; }
    size_t page_size() const noexcept { return page_size_; }
    size_t num_pages() const noexcept { return pages_.size(); }
    const std::string& backing_filepath() const noexcept { return backing_filepath_; }
    int file_descriptor() const noexcept { return fd_; }

    VirtualPage& get_page(size_t page_idx);
    const VirtualPage& get_page(size_t page_idx) const;

    size_t resident_ram_bytes() const noexcept;
    size_t resident_nvme_bytes() const noexcept;

    void mark_accessed(size_t page_idx, uint64_t timestamp);
    void mark_dirty(size_t page_idx);

    size_t page_index_for_offset(size_t byte_offset) const;

    std::recursive_mutex& table_mutex() { return table_mutex_; }

private:
    size_t total_size_bytes_ = 0;
    size_t page_size_ = 2 * 1024 * 1024;
    std::string backing_filepath_;
    int fd_ = -1;
    std::vector<VirtualPage> pages_;
    mutable std::recursive_mutex table_mutex_;
};

} // namespace memory
} // namespace openkl
