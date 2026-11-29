#include "openkl/ipc/shm_ring_buffer.hpp"
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <chrono>
#include <iostream>

namespace openkl {
namespace ipc {

static inline size_t align_up_64(size_t n) {
    return (n + 63) & ~63;
}

std::string SharedTensorRingBuffer::normalize_shm_name(const std::string& name) {
    if (name.empty()) {
        return "/openkl_ring_default";
    }
    std::string s = name;
    if (s[0] != '/') {
        s = "/" + s;
    }
    // Replace inner slashes after index 0 to avoid path issues on Darwin
    for (size_t i = 1; i < s.size(); ++i) {
        if (s[i] == '/') s[i] = '_';
    }
    return s;
}

std::shared_ptr<SharedTensorRingBuffer> SharedTensorRingBuffer::create(
    const std::string& name,
    const std::vector<int64_t>& shape,
    DataType dtype,
    uint32_t capacity,
    bool unlink_existing) {

    if (shape.empty() || shape.size() > 8) {
        throw std::invalid_argument("SharedTensorRingBuffer: shape rank must be between 1 and 8");
    }
    if (capacity == 0) {
        throw std::invalid_argument("SharedTensorRingBuffer: capacity must be >= 1");
    }

    std::string shm_name = normalize_shm_name(name);

    if (unlink_existing) {
        shm_unlink(shm_name.c_str());
    }

    size_t total_elements = 1;
    for (auto d : shape) {
        if (d <= 0) throw std::invalid_argument("SharedTensorRingBuffer: shape dimensions must be positive");
        total_elements *= static_cast<size_t>(d);
    }
    size_t item_sz = data_type_size(dtype);
    size_t payload_bytes = total_elements * item_sz;
    size_t slot_stride = align_up_64(sizeof(SlotHeader) + payload_bytes);
    size_t header_bytes = align_up_64(sizeof(TensorRingHeader));
    size_t total_shm_bytes = header_bytes + (capacity * slot_stride);

    int fd = shm_open(shm_name.c_str(), O_CREAT | O_RDWR, 0666);
    if (fd < 0) {
        throw std::runtime_error("shm_open failed for " + shm_name + ": " + std::string(strerror(errno)));
    }

    if (ftruncate(fd, total_shm_bytes) != 0) {
        ::close(fd);
        shm_unlink(shm_name.c_str());
        throw std::runtime_error("ftruncate failed for " + shm_name + ": " + std::string(strerror(errno)));
    }

    void* ptr = mmap(nullptr, total_shm_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        ::close(fd);
        shm_unlink(shm_name.c_str());
        throw std::runtime_error("mmap failed for " + shm_name + ": " + std::string(strerror(errno)));
    }

    // Zero out memory to initialize clean atomic states
    std::memset(ptr, 0, total_shm_bytes);

    TensorRingHeader* hdr = reinterpret_cast<TensorRingHeader*>(ptr);
    hdr->magic = SHM_RING_MAGIC;
    hdr->version = SHM_RING_VERSION;
    hdr->capacity = capacity;
    hdr->ndim = static_cast<uint32_t>(shape.size());
    hdr->dtype = static_cast<uint32_t>(dtype);
    hdr->slot_payload_bytes = payload_bytes;
    hdr->slot_stride_bytes = slot_stride;
    for (size_t i = 0; i < shape.size(); ++i) {
        hdr->shape[i] = shape[i];
    }
    hdr->write_head.store(0, std::memory_order_relaxed);
    hdr->write_commit.store(0, std::memory_order_relaxed);
    hdr->read_head.store(0, std::memory_order_relaxed);
    hdr->read_commit.store(0, std::memory_order_relaxed);
    hdr->active_producers.store(1, std::memory_order_relaxed);
    hdr->active_consumers.store(0, std::memory_order_relaxed);
    hdr->is_closed.store(false, std::memory_order_relaxed);

    return std::make_shared<SharedTensorRingBuffer>(shm_name, true, fd, ptr, total_shm_bytes);
}

std::shared_ptr<SharedTensorRingBuffer> SharedTensorRingBuffer::attach(
    const std::string& name,
    uint32_t timeout_ms) {

    std::string shm_name = normalize_shm_name(name);

    int fd = -1;
    auto start_time = std::chrono::steady_clock::now();
    while (true) {
        fd = shm_open(shm_name.c_str(), O_RDWR, 0666);
        if (fd >= 0) break;

        auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start_time).count();
        if (elapsed > timeout_ms) {
            throw std::runtime_error("SharedTensorRingBuffer::attach timed out waiting for " + shm_name);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }

    struct stat sb;
    if (fstat(fd, &sb) != 0) {
        ::close(fd);
        throw std::runtime_error("fstat failed on shared memory descriptor: " + std::string(strerror(errno)));
    }
    size_t total_bytes = sb.st_size;

    void* ptr = mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("mmap failed for attach " + shm_name + ": " + std::string(strerror(errno)));
    }

    TensorRingHeader* hdr = reinterpret_cast<TensorRingHeader*>(ptr);
    if (hdr->magic != SHM_RING_MAGIC) {
        munmap(ptr, total_bytes);
        ::close(fd);
        throw std::runtime_error("SharedTensorRingBuffer attach failed: Invalid magic header 0x" + std::to_string(hdr->magic));
    }

    hdr->active_consumers.fetch_add(1, std::memory_order_relaxed);

    return std::make_shared<SharedTensorRingBuffer>(shm_name, false, fd, ptr, total_bytes);
}

SharedTensorRingBuffer::SharedTensorRingBuffer(const std::string& name, bool is_creator, int fd, void* mapped_ptr, size_t total_bytes)
    : name_(name), is_creator_(is_creator), shm_fd_(fd), mapped_ptr_(mapped_ptr), total_bytes_(total_bytes) {
}

SharedTensorRingBuffer::~SharedTensorRingBuffer() {
    close();
    if (is_creator_) {
        unlink();
    }
}

void SharedTensorRingBuffer::close() {
    if (closed_.exchange(true)) {
        return;
    }
    if (mapped_ptr_ && mapped_ptr_ != MAP_FAILED) {
        header()->is_closed.store(true, std::memory_order_release);
        munmap(mapped_ptr_, total_bytes_);
        mapped_ptr_ = nullptr;
    }
    if (shm_fd_ >= 0) {
        ::close(shm_fd_);
        shm_fd_ = -1;
    }
}

void SharedTensorRingBuffer::unlink() {
    if (!name_.empty()) {
        shm_unlink(name_.c_str());
    }
}

uint8_t* SharedTensorRingBuffer::slot_addr(uint32_t slot_idx) noexcept {
    size_t header_bytes = align_up_64(sizeof(TensorRingHeader));
    return static_cast<uint8_t*>(mapped_ptr_) + header_bytes + (slot_idx * header()->slot_stride_bytes);
}

const uint8_t* SharedTensorRingBuffer::slot_addr(uint32_t slot_idx) const noexcept {
    size_t header_bytes = align_up_64(sizeof(TensorRingHeader));
    return static_cast<const uint8_t*>(mapped_ptr_) + header_bytes + (slot_idx * header()->slot_stride_bytes);
}

SlotHeader* SharedTensorRingBuffer::slot_header(uint32_t slot_idx) noexcept {
    return reinterpret_cast<SlotHeader*>(slot_addr(slot_idx));
}

const SlotHeader* SharedTensorRingBuffer::slot_header(uint32_t slot_idx) const noexcept {
    return reinterpret_cast<const SlotHeader*>(slot_addr(slot_idx));
}

uint8_t* SharedTensorRingBuffer::slot_payload(uint32_t slot_idx) noexcept {
    return slot_addr(slot_idx) + align_up_64(sizeof(SlotHeader));
}

const uint8_t* SharedTensorRingBuffer::slot_payload(uint32_t slot_idx) const noexcept {
    return slot_addr(slot_idx) + align_up_64(sizeof(SlotHeader));
}

bool SharedTensorRingBuffer::is_empty() const {
    if (!mapped_ptr_) return true;
    return header()->write_commit.load(std::memory_order_acquire) == header()->read_commit.load(std::memory_order_acquire);
}

bool SharedTensorRingBuffer::is_full() const {
    if (!mapped_ptr_) return false;
    uint64_t w = header()->write_head.load(std::memory_order_acquire);
    uint64_t r = header()->read_commit.load(std::memory_order_acquire);
    return (w - r) >= header()->capacity;
}

uint32_t SharedTensorRingBuffer::size() const {
    if (!mapped_ptr_) return 0;
    uint64_t w = header()->write_commit.load(std::memory_order_acquire);
    uint64_t r = header()->read_commit.load(std::memory_order_acquire);
    return (w >= r) ? static_cast<uint32_t>(w - r) : 0;
}

uint32_t SharedTensorRingBuffer::capacity() const {
    if (!mapped_ptr_) return 0;
    return header()->capacity;
}

std::vector<int64_t> SharedTensorRingBuffer::shape() const {
    if (!mapped_ptr_) return {};
    std::vector<int64_t> res;
    for (uint32_t i = 0; i < header()->ndim; ++i) {
        res.push_back(header()->shape[i]);
    }
    return res;
}

DataType SharedTensorRingBuffer::dtype() const {
    if (!mapped_ptr_) return DataType::Float32;
    return static_cast<DataType>(header()->dtype);
}

bool SharedTensorRingBuffer::push(const NDArray& tensor, bool block, uint32_t timeout_us) {
    if (!mapped_ptr_ || closed_.load()) {
        return false;
    }

    // Verify compatibility
    if (tensor.shape() != shape()) {
        throw std::invalid_argument("SharedTensorRingBuffer::push: tensor shape does not match queue shape");
    }
    if (tensor.dtype() != dtype()) {
        throw std::invalid_argument("SharedTensorRingBuffer::push: tensor dtype does not match queue dtype");
    }

    uint32_t cap = header()->capacity;
    uint64_t current_w = 0;
    auto start_time = std::chrono::steady_clock::now();

    while (true) {
        current_w = header()->write_head.load(std::memory_order_acquire);
        uint64_t r_commit = header()->read_commit.load(std::memory_order_acquire);

        if ((current_w - r_commit) < cap) {
            // Attempt to claim slot with CAS
            if (header()->write_head.compare_exchange_weak(current_w, current_w + 1,
                                                           std::memory_order_acq_rel,
                                                           std::memory_order_acquire)) {
                break; // Slot claimed successfully
            }
            continue; // CAS failed due to contending producer, retry immediately
        }

        if (!block) {
            return false;
        }

        auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start_time).count();
        if (elapsed > timeout_us) {
            return false;
        }
        std::this_thread::yield();
    }

    uint32_t slot_idx = static_cast<uint32_t>(current_w % cap);
    SlotHeader* s_hdr = slot_header(slot_idx);

    // Wait until previous reader has fully freed this slot
    while (s_hdr->state.load(std::memory_order_acquire) != static_cast<uint32_t>(SlotState::Empty)) {
        std::this_thread::yield();
    }

    s_hdr->state.store(static_cast<uint32_t>(SlotState::Writing), std::memory_order_release);

    // Copy contiguous tensor payload into shared memory slot
    uint8_t* dst = slot_payload(slot_idx);
    const void* src = tensor.raw_data();
    size_t nbytes = tensor.nbytes();

    if (tensor.is_c_contiguous()) {
        std::memcpy(dst, src, nbytes);
    } else {
        auto contig = tensor.ascontiguousarray();
        std::memcpy(dst, contig->raw_data(), nbytes);
    }

    s_hdr->sequence = static_cast<uint32_t>(current_w);
    s_hdr->timestamp_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
    s_hdr->payload_bytes = nbytes;

    s_hdr->state.store(static_cast<uint32_t>(SlotState::Committed), std::memory_order_release);

    // Advance write_commit cursor once all preceding slots are committed
    while (header()->write_commit.load(std::memory_order_acquire) != current_w) {
        std::this_thread::yield();
    }
    header()->write_commit.store(current_w + 1, std::memory_order_release);

    return true;
}

std::pair<std::shared_ptr<NDArray>, uint64_t> SharedTensorRingBuffer::acquire_write_slot(bool block, uint32_t timeout_us) {
    if (!mapped_ptr_ || closed_.load()) {
        return {nullptr, 0};
    }

    uint32_t cap = header()->capacity;
    uint64_t current_w = 0;
    auto start_time = std::chrono::steady_clock::now();

    while (true) {
        current_w = header()->write_head.load(std::memory_order_acquire);
        uint64_t r_commit = header()->read_commit.load(std::memory_order_acquire);

        if ((current_w - r_commit) < cap) {
            if (header()->write_head.compare_exchange_weak(current_w, current_w + 1,
                                                           std::memory_order_acq_rel,
                                                           std::memory_order_acquire)) {
                break;
            }
            continue;
        }

        if (!block) {
            return {nullptr, 0};
        }

        auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start_time).count();
        if (elapsed > timeout_us) {
            return {nullptr, 0};
        }
        std::this_thread::yield();
    }

    uint32_t slot_idx = static_cast<uint32_t>(current_w % cap);
    SlotHeader* s_hdr = slot_header(slot_idx);

    while (s_hdr->state.load(std::memory_order_acquire) != static_cast<uint32_t>(SlotState::Empty)) {
        std::this_thread::yield();
    }

    s_hdr->state.store(static_cast<uint32_t>(SlotState::Writing), std::memory_order_release);

    uint8_t* dst = slot_payload(slot_idx);
    auto view = NDArray::from_raw_data(dst, shape(), dtype(), DeviceType::CPU, false);
    return {view, current_w};
}

bool SharedTensorRingBuffer::commit_write_slot(uint64_t slot_index) {
    if (!mapped_ptr_) return false;
    uint32_t cap = header()->capacity;
    uint32_t slot_idx = static_cast<uint32_t>(slot_index % cap);
    SlotHeader* s_hdr = slot_header(slot_idx);

    s_hdr->sequence = static_cast<uint32_t>(slot_index);
    s_hdr->timestamp_ns = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
    s_hdr->payload_bytes = header()->slot_payload_bytes;
    s_hdr->state.store(static_cast<uint32_t>(SlotState::Committed), std::memory_order_release);

    while (header()->write_commit.load(std::memory_order_acquire) != slot_index) {
        std::this_thread::yield();
    }
    header()->write_commit.store(slot_index + 1, std::memory_order_release);
    return true;
}

std::shared_ptr<NDArray> SharedTensorRingBuffer::pop(bool block, uint32_t timeout_us) {
    if (!mapped_ptr_ || closed_.load()) {
        return nullptr;
    }

    uint32_t cap = header()->capacity;
    uint64_t current_r = 0;
    auto start_time = std::chrono::steady_clock::now();

    while (true) {
        current_r = header()->read_head.load(std::memory_order_acquire);
        uint64_t w_commit = header()->write_commit.load(std::memory_order_acquire);

        if (current_r < w_commit) {
            if (header()->read_head.compare_exchange_weak(current_r, current_r + 1,
                                                          std::memory_order_acq_rel,
                                                          std::memory_order_acquire)) {
                break;
            }
            continue;
        }

        if (!block) {
            return nullptr;
        }

        auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start_time).count();
        if (elapsed > timeout_us) {
            return nullptr;
        }
        std::this_thread::yield();
    }

    uint32_t slot_idx = static_cast<uint32_t>(current_r % cap);
    SlotHeader* s_hdr = slot_header(slot_idx);

    while (s_hdr->state.load(std::memory_order_acquire) != static_cast<uint32_t>(SlotState::Committed)) {
        std::this_thread::yield();
    }

    s_hdr->state.store(static_cast<uint32_t>(SlotState::Reading), std::memory_order_release);

    const uint8_t* src = slot_payload(slot_idx);
    // Create copy for standard pop
    auto arr = NDArray::from_raw_data(src, shape(), dtype(), DeviceType::CPU, true);

    s_hdr->state.store(static_cast<uint32_t>(SlotState::Empty), std::memory_order_release);

    while (header()->read_commit.load(std::memory_order_acquire) != current_r) {
        std::this_thread::yield();
    }
    header()->read_commit.store(current_r + 1, std::memory_order_release);

    return arr;
}

std::shared_ptr<NDArray> SharedTensorRingBuffer::pop_zero_copy(bool block, uint32_t timeout_us) {
    if (!mapped_ptr_ || closed_.load()) {
        return nullptr;
    }

    uint32_t cap = header()->capacity;
    uint64_t current_r = 0;
    auto start_time = std::chrono::steady_clock::now();

    while (true) {
        current_r = header()->read_head.load(std::memory_order_acquire);
        uint64_t w_commit = header()->write_commit.load(std::memory_order_acquire);

        if (current_r < w_commit) {
            if (header()->read_head.compare_exchange_weak(current_r, current_r + 1,
                                                          std::memory_order_acq_rel,
                                                          std::memory_order_acquire)) {
                break;
            }
            continue;
        }

        if (!block) {
            return nullptr;
        }

        auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start_time).count();
        if (elapsed > timeout_us) {
            return nullptr;
        }
        std::this_thread::yield();
    }

    uint32_t slot_idx = static_cast<uint32_t>(current_r % cap);
    SlotHeader* s_hdr = slot_header(slot_idx);

    while (s_hdr->state.load(std::memory_order_acquire) != static_cast<uint32_t>(SlotState::Committed)) {
        std::this_thread::yield();
    }

    s_hdr->state.store(static_cast<uint32_t>(SlotState::Reading), std::memory_order_release);

    uint8_t* src = slot_payload(slot_idx);
    // Zero-copy non-owning NDArray view directly over shared memory!
    auto arr = NDArray::from_raw_data(src, shape(), dtype(), DeviceType::CPU, false);

    s_hdr->state.store(static_cast<uint32_t>(SlotState::Empty), std::memory_order_release);

    while (header()->read_commit.load(std::memory_order_acquire) != current_r) {
        std::this_thread::yield();
    }
    header()->read_commit.store(current_r + 1, std::memory_order_release);

    return arr;
}

QueueStats SharedTensorRingBuffer::get_stats() const {
    QueueStats s;
    if (!mapped_ptr_) return s;
    s.total_writes = header()->write_commit.load(std::memory_order_relaxed);
    s.total_reads = header()->read_commit.load(std::memory_order_relaxed);
    s.capacity = header()->capacity;
    s.current_occupancy = size();
    return s;
}

} // namespace ipc
} // namespace openkl
