#pragma once

#include "openkl/core/table.hpp"
#include "openkl/core/column.hpp"
#include <string>
#include <vector>
#include <memory>
#include <cstdint>
#include <atomic>

namespace openkl {
namespace ipc {

// Shared memory segment header
struct SharedMemoryHeader {
    uint32_t magic = 0x4F4B4C53; // 'OKLS'
    uint32_t version = 1;
    uint64_t total_size = 0;
    uint64_t num_rows = 0;
    uint32_t num_cols = 0;
    uint32_t flags = 0;
};

// Column descriptor in shared memory
struct SharedColumnDesc {
    char name[64];
    uint32_t type; // DataType enum
    uint64_t offset_bytes;
    uint64_t length_bytes;
};

class SharedMemoryTable {
public:
    SharedMemoryTable() = default;
    ~SharedMemoryTable();

    // Create shared memory region from Table and publish under name
    static std::shared_ptr<SharedMemoryTable> create(const std::string& name, const Table& table);

    // Attach to existing shared memory table by name (zero-copy read)
    static std::shared_ptr<SharedMemoryTable> attach(const std::string& name);

    // Unlink / destroy shared memory region
    static void unlink(const std::string& name);

    std::shared_ptr<Table> get_table() const { return table_; }
    const std::string& name() const { return name_; }
    size_t size_bytes() const { return size_bytes_; }

private:
    std::string name_;
    int shm_fd_{-1};
    void* mapped_ptr_{nullptr};
    size_t size_bytes_{0};
    bool is_owner_{false};
    std::shared_ptr<Table> table_{nullptr};
};

// POSIX Shared Memory Ring Buffer for high-speed streaming IPC (100+ GB/s)
struct RingBufferHeader {
    std::atomic<uint64_t> write_pos{0};
    std::atomic<uint64_t> read_pos{0};
    uint64_t capacity{0};
    uint64_t event_size{0};
};

class SharedMemoryRingBuffer {
public:
    SharedMemoryRingBuffer(const std::string& name, size_t capacity_bytes, bool create_new = true);
    ~SharedMemoryRingBuffer();

    bool push(const void* data, size_t bytes);
    bool pop(void* out_data, size_t bytes);
    size_t available_read() const;
    size_t available_write() const;

    static void unlink(const std::string& name);

private:
    std::string name_;
    int shm_fd_{-1};
    void* mapped_ptr_{nullptr};
    size_t size_bytes_{0};
    bool is_owner_{false};
    RingBufferHeader* header_{nullptr};
    uint8_t* buffer_data_{nullptr};
};

} // namespace ipc
} // namespace openkl
