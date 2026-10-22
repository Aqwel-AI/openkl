#include "openkl/memory/virtual_page_table.hpp"
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <stdexcept>
#include <iostream>
#include <cstdlib>

namespace openkl {
namespace memory {

VirtualPageTable::VirtualPageTable(size_t total_size_bytes,
                                   size_t page_size,
                                   const std::string& backing_filepath)
    : total_size_bytes_(total_size_bytes),
      page_size_(page_size > 0 ? page_size : (2 * 1024 * 1024)),
      backing_filepath_(backing_filepath) {

    if (backing_filepath_.empty()) {
        char temp_pattern[] = "/tmp/openkl_page_XXXXXX";
        int temp_fd = mkstemp(temp_pattern);
        if (temp_fd >= 0) {
            fd_ = temp_fd;
            backing_filepath_ = temp_pattern;
        } else {
            throw std::runtime_error("Failed to create temporary backing file for VirtualPageTable");
        }
    } else {
        fd_ = ::open(backing_filepath_.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
        if (fd_ < 0) {
            throw std::runtime_error("Failed to open backing file: " + backing_filepath_);
        }
    }

    // Initialize virtual page descriptors
    size_t num_pages = (total_size_bytes_ + page_size_ - 1) / page_size_;
    pages_.resize(num_pages);

    for (size_t i = 0; i < num_pages; ++i) {
        VirtualPage& page = pages_[i];
        page.page_id = i;
        page.offset_in_buffer = i * page_size_;
        size_t rem = total_size_bytes_ - page.offset_in_buffer;
        page.size_bytes = (rem < page_size_) ? rem : page_size_;
        page.state = PageState::Unallocated;
        page.last_access_timestamp = 0;
        page.host_ptr = nullptr;
        page.file_offset = static_cast<int64_t>(page.offset_in_buffer);
        page.is_dirty = false;
    }
}

VirtualPageTable::~VirtualPageTable() {
    std::lock_guard<std::recursive_mutex> lock(table_mutex_);
    for (auto& page : pages_) {
        if (page.host_ptr != nullptr) {
            std::free(page.host_ptr);
            page.host_ptr = nullptr;
        }
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    if (!backing_filepath_.empty()) {
        ::unlink(backing_filepath_.c_str());
    }
}

VirtualPage& VirtualPageTable::get_page(size_t page_idx) {
    if (page_idx >= pages_.size()) {
        throw std::out_of_range("Virtual page index out of range: " + std::to_string(page_idx));
    }
    return pages_[page_idx];
}

const VirtualPage& VirtualPageTable::get_page(size_t page_idx) const {
    if (page_idx >= pages_.size()) {
        throw std::out_of_range("Virtual page index out of range: " + std::to_string(page_idx));
    }
    return pages_[page_idx];
}

size_t VirtualPageTable::resident_ram_bytes() const noexcept {
    std::lock_guard<std::recursive_mutex> lock(table_mutex_);
    size_t total = 0;
    for (const auto& page : pages_) {
        if (page.state == PageState::InRAM && page.host_ptr != nullptr) {
            total += page.size_bytes;
        }
    }
    return total;
}

size_t VirtualPageTable::resident_nvme_bytes() const noexcept {
    std::lock_guard<std::recursive_mutex> lock(table_mutex_);
    size_t total = 0;
    for (const auto& page : pages_) {
        if (page.state == PageState::InNVMe) {
            total += page.size_bytes;
        }
    }
    return total;
}

void VirtualPageTable::mark_accessed(size_t page_idx, uint64_t timestamp) {
    if (page_idx < pages_.size()) {
        pages_[page_idx].last_access_timestamp = timestamp;
    }
}

void VirtualPageTable::mark_dirty(size_t page_idx) {
    if (page_idx < pages_.size()) {
        pages_[page_idx].is_dirty = true;
    }
}

size_t VirtualPageTable::page_index_for_offset(size_t byte_offset) const {
    if (page_size_ == 0) return 0;
    return byte_offset / page_size_;
}

} // namespace memory
} // namespace openkl
