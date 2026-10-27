#include "openkl/snapshot/cow_checkpoint.hpp"
#include <cstring>
#include <iostream>
#include <unistd.h>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <mach/vm_map.h>
#else
#include <sys/mman.h>
#endif

namespace openkl {
namespace snapshot {

static size_t get_system_page_size() {
    long sz = ::sysconf(_SC_PAGESIZE);
    return sz > 0 ? static_cast<size_t>(sz) : 4096;
}

CheckpointSnapshot::CheckpointSnapshot(uint64_t snapshot_id, const std::string& tag)
    : snapshot_id_(snapshot_id), tag_(tag) {
    auto now = std::chrono::high_resolution_clock::now();
    timestamp_ns_ = std::chrono::duration_cast<std::chrono::nanoseconds>(now.time_since_epoch()).count();
}

CheckpointSnapshot::~CheckpointSnapshot() {
    release();
}

CheckpointSnapshot::CheckpointSnapshot(CheckpointSnapshot&& other) noexcept
    : snapshot_id_(other.snapshot_id_),
      tag_(std::move(other.tag_)),
      timestamp_ns_(other.timestamp_ns_),
      records_(std::move(other.records_)) {
    other.snapshot_id_ = 0;
    other.timestamp_ns_ = 0;
    other.records_.clear();
}

CheckpointSnapshot& CheckpointSnapshot::operator=(CheckpointSnapshot&& other) noexcept {
    if (this != &other) {
        release();
        snapshot_id_ = other.snapshot_id_;
        tag_ = std::move(other.tag_);
        timestamp_ns_ = other.timestamp_ns_;
        records_ = std::move(other.records_);

        other.snapshot_id_ = 0;
        other.timestamp_ns_ = 0;
        other.records_.clear();
    }
    return *this;
}

size_t CheckpointSnapshot::total_bytes_tracked() const {
    size_t total = 0;
    for (const auto& rec : records_) {
        total += rec.size_bytes;
    }
    return total;
}

void CheckpointSnapshot::add_record(SnapshotTensorRecord record) {
    records_.push_back(std::move(record));
}

bool CheckpointSnapshot::restore() {
    bool ok = true;
    for (const auto& rec : records_) {
        if (!rec.original_data_ptr || !rec.clone_page_addr || rec.size_bytes == 0) {
            continue;
        }

        const char* src = reinterpret_cast<const char*>(rec.clone_page_addr) + rec.page_offset;
        char* dst = reinterpret_cast<char*>(rec.original_data_ptr);

        // Instant bit-exact restoration
        std::memcpy(dst, src, rec.size_bytes);
    }
    return ok;
}

void CheckpointSnapshot::release() {
    for (auto& rec : records_) {
        if (rec.clone_page_addr && rec.clone_size_bytes > 0) {
#if defined(__APPLE__)
            if (rec.is_page_cloned) {
                ::vm_deallocate(mach_task_self(),
                                reinterpret_cast<vm_address_t>(rec.clone_page_addr),
                                rec.clone_size_bytes);
            } else {
                std::free(rec.clone_page_addr);
            }
#else
            if (rec.is_page_cloned) {
                ::munmap(rec.clone_page_addr, rec.clone_size_bytes);
            } else {
                std::free(rec.clone_page_addr);
            }
#endif
            rec.clone_page_addr = nullptr;
            rec.clone_size_bytes = 0;
        }
    }
    records_.clear();
}

CoWCheckpointManager::CoWCheckpointManager() = default;

CoWCheckpointManager::~CoWCheckpointManager() {
    snapshots_.clear();
    registered_tensors_.clear();
}

void CoWCheckpointManager::register_tensor(const std::string& name,
                                           void* data_ptr,
                                           size_t size_bytes,
                                           const std::vector<size_t>& shape,
                                           DataType dtype) {
    if (!data_ptr || size_bytes == 0) return;
    registered_tensors_[name] = {name, data_ptr, size_bytes, shape, dtype};
}

void CoWCheckpointManager::unregister_tensor(const std::string& name) {
    registered_tensors_.erase(name);
}

void CoWCheckpointManager::clear_registered_tensors() {
    registered_tensors_.clear();
}

size_t CoWCheckpointManager::total_managed_bytes() const {
    size_t total = 0;
    for (const auto& kv : registered_tensors_) {
        total += kv.second.size_bytes;
    }
    return total;
}

std::shared_ptr<CheckpointSnapshot> CoWCheckpointManager::create_checkpoint(const std::string& tag) {
    auto snapshot = std::make_shared<CheckpointSnapshot>(next_snapshot_id_++, tag);
    size_t page_sz = get_system_page_size();

    for (const auto& kv : registered_tensors_) {
        const auto& item = kv.second;
        SnapshotTensorRecord rec;
        rec.name = item.name;
        rec.original_data_ptr = item.data_ptr;
        rec.size_bytes = item.size_bytes;
        rec.shape = item.shape;
        rec.dtype = item.dtype;

        uintptr_t uptr = reinterpret_cast<uintptr_t>(item.data_ptr);
        uintptr_t page_base = uptr & ~(page_sz - 1);
        rec.page_offset = uptr - page_base;
        rec.clone_size_bytes = (rec.page_offset + item.size_bytes + page_sz - 1) & ~(page_sz - 1);

#if defined(__APPLE__)
        vm_address_t clone_addr = 0;
        kern_return_t kr = ::vm_allocate(mach_task_self(),
                                          &clone_addr,
                                          rec.clone_size_bytes,
                                          VM_FLAGS_ANYWHERE);
        if (kr == KERN_SUCCESS) {
            kr = ::vm_copy(mach_task_self(),
                           static_cast<vm_address_t>(page_base),
                           rec.clone_size_bytes,
                           clone_addr);
            if (kr == KERN_SUCCESS) {
                rec.clone_page_addr = reinterpret_cast<void*>(clone_addr);
                rec.is_page_cloned = true;
            } else {
                ::vm_deallocate(mach_task_self(), clone_addr, rec.clone_size_bytes);
            }
        }
#else
        void* clone_addr = ::mmap(nullptr, rec.clone_size_bytes,
                                  PROT_READ | PROT_WRITE,
                                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (clone_addr != MAP_FAILED) {
            std::memcpy(clone_addr, reinterpret_cast<const void*>(page_base), rec.clone_size_bytes);
            rec.clone_page_addr = clone_addr;
            rec.is_page_cloned = true;
        }
#endif

        // Fallback to malloc copy if virtual page allocation fails
        if (!rec.clone_page_addr) {
            void* mem = std::malloc(item.size_bytes);
            if (mem) {
                std::memcpy(mem, item.data_ptr, item.size_bytes);
                rec.clone_page_addr = mem;
                rec.clone_size_bytes = item.size_bytes;
                rec.page_offset = 0;
                rec.is_page_cloned = false;
            }
        }

        snapshot->add_record(std::move(rec));
    }

    snapshots_.push_back(snapshot);
    return snapshot;
}

bool CoWCheckpointManager::restore(const CheckpointSnapshot& snapshot) {
    return const_cast<CheckpointSnapshot&>(snapshot).restore();
}

std::shared_ptr<CheckpointSnapshot> CoWCheckpointManager::get_snapshot_by_id(uint64_t id) const {
    for (const auto& s : snapshots_) {
        if (s && s->id() == id) {
            return s;
        }
    }
    return nullptr;
}

} // namespace snapshot
} // namespace openkl
