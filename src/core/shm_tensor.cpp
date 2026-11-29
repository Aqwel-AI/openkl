#include "openkl/storage/shm_tensor.hpp"
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <chrono>

namespace openkl {
namespace storage {

static const uint64_t SHM_RING_MAGIC = 0x4B4E5053484D5242ULL; // "KNPSHMRB"

static inline size_t align64(size_t n) {
    return (n + 63) & ~size_t(63);
}

static inline std::string sanitize_shm_name(const std::string& name) {
    if (name.empty()) return "/openkl_shm_tensor";
    return (name[0] == '/') ? name : ("/" + name);
}

SharedTensorRingBuffer::SharedTensorRingBuffer(const std::string& name,
                                             bool is_owner,
                                             int shm_fd,
                                             void* mapped_ptr,
                                             size_t total_size)
    : name_(name),
      is_owner_(is_owner),
      shm_fd_(shm_fd),
      mapped_ptr_(mapped_ptr),
      total_size_(total_size) {}

SharedTensorRingBuffer::~SharedTensorRingBuffer() {
    close();
}

void SharedTensorRingBuffer::close() {
    if (mapped_ptr_ && mapped_ptr_ != MAP_FAILED) {
        munmap(mapped_ptr_, total_size_);
        mapped_ptr_ = nullptr;
    }
    if (shm_fd_ >= 0) {
        ::close(shm_fd_);
        shm_fd_ = -1;
    }
    if (is_owner_) {
        shm_unlink(sanitize_shm_name(name_).c_str());
        is_owner_ = false;
    }
}

uint8_t* SharedTensorRingBuffer::slot_base(uint32_t idx) noexcept {
    if (!mapped_ptr_) return nullptr;
    size_t header_size = align64(sizeof(ShmRingHeader));
    size_t slot_stride = align64(sizeof(ShmSlotHeader) + header()->slot_bytes);
    return static_cast<uint8_t*>(mapped_ptr_) + header_size + idx * slot_stride;
}

const uint8_t* SharedTensorRingBuffer::slot_base(uint32_t idx) const noexcept {
    if (!mapped_ptr_) return nullptr;
    size_t header_size = align64(sizeof(ShmRingHeader));
    size_t slot_stride = align64(sizeof(ShmSlotHeader) + header()->slot_bytes);
    return static_cast<const uint8_t*>(mapped_ptr_) + header_size + idx * slot_stride;
}

std::shared_ptr<SharedTensorRingBuffer> SharedTensorRingBuffer::create(const std::string& name,
                                                                     const std::vector<int64_t>& shape,
                                                                     DataType dtype,
                                                                     uint32_t capacity) {
    if (capacity == 0) capacity = 4;
    std::string shm_name = sanitize_shm_name(name);

    // Unlink old segment if it lingered from prior run
    shm_unlink(shm_name.c_str());

    int64_t num_elements = 1;
    for (int64_t dim : shape) {
        num_elements *= dim;
    }
    uint64_t slot_bytes = static_cast<uint64_t>(num_elements * data_type_size(dtype));

    size_t header_size = align64(sizeof(ShmRingHeader));
    size_t slot_stride = align64(sizeof(ShmSlotHeader) + slot_bytes);
    size_t total_size = header_size + capacity * slot_stride;

    int fd = shm_open(shm_name.c_str(), O_RDWR | O_CREAT | O_EXCL, 0666);
    if (fd < 0) {
        // Fallback without O_EXCL if already unlinked
        fd = shm_open(shm_name.c_str(), O_RDWR | O_CREAT, 0666);
    }
    if (fd < 0) {
        throw std::runtime_error("SharedTensorRingBuffer: Failed to create shm_open for: " + shm_name);
    }

    if (ftruncate(fd, total_size) != 0) {
        ::close(fd);
        shm_unlink(shm_name.c_str());
        throw std::runtime_error("SharedTensorRingBuffer: Failed to ftruncate shm segment: " + shm_name);
    }

    void* ptr = mmap(nullptr, total_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        ::close(fd);
        shm_unlink(shm_name.c_str());
        throw std::runtime_error("SharedTensorRingBuffer: Failed to mmap shm segment: " + shm_name);
    }

    std::memset(ptr, 0, total_size);

    ShmRingHeader* hdr = reinterpret_cast<ShmRingHeader*>(ptr);
    hdr->magic = SHM_RING_MAGIC;
    hdr->version = 1;
    hdr->capacity = capacity;
    hdr->ndim = static_cast<uint32_t>(shape.size());
    hdr->dtype = static_cast<uint32_t>(dtype);
    hdr->slot_bytes = slot_bytes;
    for (size_t i = 0; i < shape.size() && i < 8; ++i) {
        hdr->shape[i] = shape[i];
    }
    hdr->write_seq.store(0, std::memory_order_relaxed);
    hdr->read_seq.store(0, std::memory_order_relaxed);

    return std::make_shared<SharedTensorRingBuffer>(name, true, fd, ptr, total_size);
}

std::shared_ptr<SharedTensorRingBuffer> SharedTensorRingBuffer::attach(const std::string& name) {
    std::string shm_name = sanitize_shm_name(name);

    int fd = shm_open(shm_name.c_str(), O_RDWR, 0666);
    if (fd < 0) {
        throw std::runtime_error("SharedTensorRingBuffer: Failed to attach to shm segment: " + shm_name);
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        ::close(fd);
        throw std::runtime_error("SharedTensorRingBuffer: Failed to fstat shm segment: " + shm_name);
    }
    size_t total_size = static_cast<size_t>(st.st_size);

    void* ptr = mmap(nullptr, total_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("SharedTensorRingBuffer: Failed to mmap attached shm segment: " + shm_name);
    }

    ShmRingHeader* hdr = reinterpret_cast<ShmRingHeader*>(ptr);
    if (hdr->magic != SHM_RING_MAGIC) {
        munmap(ptr, total_size);
        ::close(fd);
        throw std::runtime_error("SharedTensorRingBuffer: Invalid magic in attached shm: " + shm_name);
    }

    return std::make_shared<SharedTensorRingBuffer>(name, false, fd, ptr, total_size);
}

bool SharedTensorRingBuffer::write_tensor(const NDArray& arr, bool block, uint32_t timeout_ms) {
    if (!mapped_ptr_) throw std::runtime_error("SharedTensorRingBuffer: Buffer is closed");

    ShmRingHeader* hdr = header();
    if (arr.nbytes() != hdr->slot_bytes) {
        throw std::invalid_argument("SharedTensorRingBuffer: Array byte size does not match ring buffer slot size");
    }

    auto start_time = std::chrono::high_resolution_clock::now();

    while (true) {
        uint64_t w_seq = hdr->write_seq.load(std::memory_order_relaxed);
        uint64_t r_seq = hdr->read_seq.load(std::memory_order_acquire);

        // Check if ring is full
        if (w_seq >= r_seq + hdr->capacity) {
            if (!block) return false;
            auto now = std::chrono::high_resolution_clock::now();
            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count() > timeout_ms) {
                return false;
            }
            std::this_thread::yield();
            continue;
        }

        uint32_t slot_idx = static_cast<uint32_t>(w_seq % hdr->capacity);
        uint8_t* base = slot_base(slot_idx);
        ShmSlotHeader* slot_hdr = reinterpret_cast<ShmSlotHeader*>(base);
        uint8_t* slot_data = base + sizeof(ShmSlotHeader);

        uint32_t expected = static_cast<uint32_t>(SlotState::Empty);
        if (!slot_hdr->state.compare_exchange_weak(expected, static_cast<uint32_t>(SlotState::Writing))) {
            if (!block) return false;
            auto now = std::chrono::high_resolution_clock::now();
            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count() > timeout_ms) {
                return false;
            }
            std::this_thread::yield();
            continue;
        }

        // Copy tensor payload into shared memory slot
        std::memcpy(slot_data, arr.raw_data(), hdr->slot_bytes);
        slot_hdr->sequence = static_cast<uint32_t>(w_seq);
        slot_hdr->timestamp_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::high_resolution_clock::now().time_since_epoch()).count();

        slot_hdr->state.store(static_cast<uint32_t>(SlotState::Ready), std::memory_order_release);
        hdr->write_seq.fetch_add(1, std::memory_order_release);
        return true;
    }
}

std::shared_ptr<NDArray> SharedTensorRingBuffer::read_tensor(bool block, uint32_t timeout_ms) {
    if (!mapped_ptr_) throw std::runtime_error("SharedTensorRingBuffer: Buffer is closed");

    ShmRingHeader* hdr = header();
    auto start_time = std::chrono::high_resolution_clock::now();

    while (true) {
        uint64_t r_seq = hdr->read_seq.load(std::memory_order_relaxed);
        uint64_t w_seq = hdr->write_seq.load(std::memory_order_acquire);

        // Check if ring is empty
        if (r_seq >= w_seq) {
            if (!block) return nullptr;
            auto now = std::chrono::high_resolution_clock::now();
            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count() > timeout_ms) {
                return nullptr;
            }
            std::this_thread::yield();
            continue;
        }

        uint32_t slot_idx = static_cast<uint32_t>(r_seq % hdr->capacity);
        uint8_t* base = slot_base(slot_idx);
        ShmSlotHeader* slot_hdr = reinterpret_cast<ShmSlotHeader*>(base);
        const uint8_t* slot_data = base + sizeof(ShmSlotHeader);

        uint32_t expected = static_cast<uint32_t>(SlotState::Ready);
        if (!slot_hdr->state.compare_exchange_weak(expected, static_cast<uint32_t>(SlotState::Reading))) {
            if (!block) return nullptr;
            auto now = std::chrono::high_resolution_clock::now();
            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count() > timeout_ms) {
                return nullptr;
            }
            std::this_thread::yield();
            continue;
        }

        std::vector<int64_t> sh(hdr->ndim);
        for (uint32_t i = 0; i < hdr->ndim; ++i) {
            sh[i] = hdr->shape[i];
        }
        DataType dt = static_cast<DataType>(hdr->dtype);

        auto arr = NDArray::create(sh, dt);
        std::memcpy(arr->raw_data(), slot_data, hdr->slot_bytes);

        slot_hdr->state.store(static_cast<uint32_t>(SlotState::Empty), std::memory_order_release);
        hdr->read_seq.fetch_add(1, std::memory_order_release);
        return arr;
    }
}

uint32_t SharedTensorRingBuffer::capacity() const {
    return header()->capacity;
}

std::vector<int64_t> SharedTensorRingBuffer::shape() const {
    const ShmRingHeader* hdr = header();
    std::vector<int64_t> s(hdr->ndim);
    for (uint32_t i = 0; i < hdr->ndim; ++i) {
        s[i] = hdr->shape[i];
    }
    return s;
}

DataType SharedTensorRingBuffer::dtype() const {
    return static_cast<DataType>(header()->dtype);
}

uint64_t SharedTensorRingBuffer::slot_bytes() const {
    return header()->slot_bytes;
}

uint64_t SharedTensorRingBuffer::write_count() const {
    return header()->write_seq.load(std::memory_order_relaxed);
}

uint64_t SharedTensorRingBuffer::read_count() const {
    return header()->read_seq.load(std::memory_order_relaxed);
}

} // namespace storage
} // namespace openkl
