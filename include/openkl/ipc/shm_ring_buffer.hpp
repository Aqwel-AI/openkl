#pragma once

#include "openkl/core/types.hpp"
#include "openkl/compute/ndarray.hpp"
#include <string>
#include <vector>
#include <memory>
#include <atomic>
#include <cstdint>
#include <chrono>

namespace openkl {
namespace ipc {

static constexpr uint64_t SHM_RING_MAGIC = 0x4F4B4C5F49504331ULL; // "OKL_IPC1"
static constexpr uint32_t SHM_RING_VERSION = 1;

enum class SlotState : uint32_t {
    Empty = 0,
    Writing = 1,
    Committed = 2,
    Reading = 3
};

struct alignas(64) SlotHeader {
    std::atomic<uint32_t> state;       // SlotState
    uint32_t sequence;                 // Monotonic slot sequence number
    uint64_t timestamp_ns;             // Nanosecond write timestamp
    uint64_t payload_bytes;            // Total bytes of payload in this slot
    uint8_t padding[40];               // Pad to 64 bytes cache line
};

struct alignas(64) TensorRingHeader {
    uint64_t magic;                    // 0x4F4B4C5F49504331ULL
    uint32_t version;                  // Protocol version (1)
    uint32_t capacity;                 // Total slots in ring buffer
    uint32_t ndim;                     // Tensor dimensions
    uint32_t dtype;                    // DataType enum integer
    uint64_t slot_payload_bytes;       // Payload size per slot
    uint64_t slot_stride_bytes;        // Stride from slot i to slot i+1
    int64_t shape[8];                  // Tensor shape (up to rank 8)
    alignas(64) std::atomic<uint64_t> write_head;   // Reserved write cursor
    alignas(64) std::atomic<uint64_t> write_commit; // Committed write cursor
    alignas(64) std::atomic<uint64_t> read_head;    // Reserved read cursor
    alignas(64) std::atomic<uint64_t> read_commit;  // Committed read cursor
    alignas(64) std::atomic<uint32_t> active_producers;
    alignas(64) std::atomic<uint32_t> active_consumers;
    std::atomic<bool> is_closed;
};

struct QueueStats {
    uint64_t total_writes = 0;
    uint64_t total_reads = 0;
    uint64_t dropped_writes = 0;
    uint64_t timeouts = 0;
    double avg_latency_us = 0.0;
    uint32_t current_occupancy = 0;
    uint32_t capacity = 0;
};

class SharedTensorRingBuffer : public std::enable_shared_from_this<SharedTensorRingBuffer> {
public:
    static std::shared_ptr<SharedTensorRingBuffer> create(
        const std::string& name,
        const std::vector<int64_t>& shape,
        DataType dtype = DataType::Float32,
        uint32_t capacity = 16,
        bool unlink_existing = true);

    static std::shared_ptr<SharedTensorRingBuffer> attach(
        const std::string& name,
        uint32_t timeout_ms = 5000);

    SharedTensorRingBuffer(const std::string& name, bool is_creator, int fd, void* mapped_ptr, size_t total_bytes);
    ~SharedTensorRingBuffer();

    // Blocking / Non-blocking Push & Pop
    bool push(const NDArray& tensor, bool block = true, uint32_t timeout_us = 1000000);
    std::shared_ptr<NDArray> pop(bool block = true, uint32_t timeout_us = 1000000);
    std::shared_ptr<NDArray> pop_zero_copy(bool block = true, uint32_t timeout_us = 1000000);

    // True zero-copy direct write acquisition into ring buffer slot
    std::pair<std::shared_ptr<NDArray>, uint64_t> acquire_write_slot(bool block = true, uint32_t timeout_us = 1000000);
    bool commit_write_slot(uint64_t slot_index);

    // State & Properties
    void close();
    void unlink();
    bool is_empty() const;
    bool is_full() const;
    uint32_t size() const;
    uint32_t capacity() const;
    std::vector<int64_t> shape() const;
    DataType dtype() const;
    const std::string& name() const { return name_; }
    bool is_creator() const { return is_creator_; }
    QueueStats get_stats() const;

private:
    std::string name_;
    bool is_creator_;
    int shm_fd_ = -1;
    void* mapped_ptr_ = nullptr;
    size_t total_bytes_ = 0;
    std::atomic<bool> closed_{false};

    TensorRingHeader* header() noexcept {
        return reinterpret_cast<TensorRingHeader*>(mapped_ptr_);
    }

    const TensorRingHeader* header() const noexcept {
        return reinterpret_cast<const TensorRingHeader*>(mapped_ptr_);
    }

    uint8_t* slot_addr(uint32_t slot_idx) noexcept;
    const uint8_t* slot_addr(uint32_t slot_idx) const noexcept;
    SlotHeader* slot_header(uint32_t slot_idx) noexcept;
    const SlotHeader* slot_header(uint32_t slot_idx) const noexcept;
    uint8_t* slot_payload(uint32_t slot_idx) noexcept;
    const uint8_t* slot_payload(uint32_t slot_idx) const noexcept;

    static std::string normalize_shm_name(const std::string& name);
};

} // namespace ipc
} // namespace openkl
