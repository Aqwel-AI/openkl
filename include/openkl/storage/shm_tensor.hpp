#pragma once

#include "openkl/compute/ndarray.hpp"
#include <string>
#include <memory>
#include <vector>
#include <atomic>
#include <cstdint>

namespace openkl {
namespace storage {

enum class SlotState : uint32_t {
    Empty = 0,
    Writing = 1,
    Ready = 2,
    Reading = 3
};

struct alignas(64) ShmSlotHeader {
    std::atomic<uint32_t> state;
    uint32_t sequence;
    uint64_t timestamp_ns;
};

struct alignas(64) ShmRingHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t capacity;
    uint32_t ndim;
    uint32_t dtype;
    uint64_t slot_bytes;
    int64_t shape[8];
    std::atomic<uint64_t> write_seq;
    std::atomic<uint64_t> read_seq;
};

class SharedTensorRingBuffer {
public:
    SharedTensorRingBuffer(const std::string& name,
                           bool is_owner,
                           int shm_fd,
                           void* mapped_ptr,
                           size_t total_size);

    ~SharedTensorRingBuffer();

    // Factory methods
    static std::shared_ptr<SharedTensorRingBuffer> create(const std::string& name,
                                                         const std::vector<int64_t>& shape,
                                                         DataType dtype,
                                                         uint32_t capacity = 4);

    static std::shared_ptr<SharedTensorRingBuffer> attach(const std::string& name);

    // Lock-free / atomic tensor streaming
    bool write_tensor(const NDArray& arr, bool block = true, uint32_t timeout_ms = 1000);
    std::shared_ptr<NDArray> read_tensor(bool block = true, uint32_t timeout_ms = 1000);

    // Close and unlink shared memory segment
    void close();

    // Properties
    const std::string& name() const noexcept { return name_; }
    bool is_owner() const noexcept { return is_owner_; }
    uint32_t capacity() const;
    std::vector<int64_t> shape() const;
    DataType dtype() const;
    uint64_t slot_bytes() const;
    uint64_t write_count() const;
    uint64_t read_count() const;

private:
    std::string name_;
    bool is_owner_;
    int shm_fd_ = -1;
    void* mapped_ptr_ = nullptr;
    size_t total_size_ = 0;

    ShmRingHeader* header() noexcept {
        return reinterpret_cast<ShmRingHeader*>(mapped_ptr_);
    }

    const ShmRingHeader* header() const noexcept {
        return reinterpret_cast<const ShmRingHeader*>(mapped_ptr_);
    }

    uint8_t* slot_base(uint32_t idx) noexcept;
    const uint8_t* slot_base(uint32_t idx) const noexcept;
};

} // namespace storage
} // namespace openkl
