#include "openkl/storage/ipc_engine.hpp"
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define MAP_FAILED NULL
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#endif
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <iostream>

namespace openkl {
namespace ipc {

static inline size_t align64(size_t n) {
    return (n + 63) & ~size_t(63);
}

// ==============================================================================
// SharedMemoryTable Implementation
// ==============================================================================

SharedMemoryTable::~SharedMemoryTable() {
    if (mapped_ptr_ && mapped_ptr_ != MAP_FAILED) {
        munmap(mapped_ptr_, size_bytes_);
    }
    if (shm_fd_ >= 0) {
        close(shm_fd_);
    }
    if (is_owner_) {
        shm_unlink(name_.c_str());
    }
}

std::shared_ptr<SharedMemoryTable> SharedMemoryTable::create(const std::string& name, const Table& table) {
    // Sanitize shm name: prevent directory traversal
    if (name.find("..") != std::string::npos) {
        throw std::invalid_argument("Invalid shared memory name: directory traversal detected");
    }
    std::string shm_name = (name[0] == '/') ? name : ("/" + name);
    // Remove old segment if any
    shm_unlink(shm_name.c_str());

    size_t num_cols = table.num_columns();
    size_t num_rows = table.num_rows();

    // Calculate layout:
    // [Header] + [num_cols * SharedColumnDesc] + aligned column data buffers
    size_t header_size = align64(sizeof(SharedMemoryHeader));
    size_t descs_size = align64(num_cols * sizeof(SharedColumnDesc));
    size_t current_offset = header_size + descs_size;

    std::vector<SharedColumnDesc> descs(num_cols);
    for (size_t c = 0; c < num_cols; ++c) {
        auto col = table.get_column(c);
        std::strncpy(descs[c].name, col->name().c_str(), sizeof(descs[c].name) - 1);
        descs[c].name[sizeof(descs[c].name) - 1] = '\0';
        descs[c].type = static_cast<uint32_t>(col->type());
        descs[c].offset_bytes = current_offset;

        size_t byte_len = 0;
        if (col->type() == DataType::Float64) byte_len = num_rows * sizeof(double);
        else if (col->type() == DataType::Float32) byte_len = num_rows * sizeof(float);
        else if (col->type() == DataType::Int32) byte_len = num_rows * sizeof(int32_t);
        else if (col->type() == DataType::Int64) byte_len = num_rows * sizeof(int64_t);
        else if (col->type() == DataType::UInt8) byte_len = num_rows * sizeof(uint8_t);
        else byte_len = num_rows * sizeof(double); // fallback

        descs[c].length_bytes = byte_len;
        current_offset += align64(byte_len);
    }

    size_t total_size = current_offset;

    // Security hardening: 0600 (S_IRUSR | S_IWUSR) restricts access to owning user only
    int fd = shm_open(shm_name.c_str(), O_CREAT | O_RDWR, 0600);
    if (fd < 0) {
        throw std::runtime_error("shm_open failed for " + shm_name);
    }

    if (ftruncate(fd, total_size) < 0) {
        close(fd);
        shm_unlink(shm_name.c_str());
        throw std::runtime_error("ftruncate failed for " + shm_name);
    }

    void* ptr = mmap(nullptr, total_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        close(fd);
        shm_unlink(shm_name.c_str());
        throw std::runtime_error("mmap failed for " + shm_name);
    }

    // Write header
    SharedMemoryHeader* hdr = reinterpret_cast<SharedMemoryHeader*>(ptr);
    hdr->magic = 0x4F4B4C53;
    hdr->version = 1;
    hdr->total_size = total_size;
    hdr->num_rows = num_rows;
    hdr->num_cols = static_cast<uint32_t>(num_cols);

    // Write column descriptors
    uint8_t* byte_ptr = reinterpret_cast<uint8_t*>(ptr);
    std::memcpy(byte_ptr + header_size, descs.data(), num_cols * sizeof(SharedColumnDesc));

    // Copy column data into shared segment
    for (size_t c = 0; c < num_cols; ++c) {
        auto col = table.get_column(c);
        void* dst = byte_ptr + descs[c].offset_bytes;
        std::memcpy(dst, col->data<uint8_t>(), descs[c].length_bytes);
    }

    auto shm_table = std::make_shared<SharedMemoryTable>();
    shm_table->name_ = shm_name;
    shm_table->shm_fd_ = fd;
    shm_table->mapped_ptr_ = ptr;
    shm_table->size_bytes_ = total_size;
    shm_table->is_owner_ = true;
    shm_table->table_ = std::make_shared<Table>(table);

    return shm_table;
}

std::shared_ptr<SharedMemoryTable> SharedMemoryTable::attach(const std::string& name) {
    std::string shm_name = (name[0] == '/') ? name : ("/" + name);
    int fd = shm_open(shm_name.c_str(), O_RDONLY, 0666);
    if (fd < 0) {
        throw std::runtime_error("shm_open attach failed for " + shm_name);
    }

    struct stat sb;
    if (fstat(fd, &sb) < 0) {
        close(fd);
        throw std::runtime_error("fstat failed on shared memory segment");
    }

    size_t total_size = static_cast<size_t>(sb.st_size);
    void* ptr = mmap(nullptr, total_size, PROT_READ, MAP_SHARED, fd, 0);
    if (ptr == MAP_FAILED) {
        close(fd);
        throw std::runtime_error("mmap attach failed for " + shm_name);
    }

    const SharedMemoryHeader* hdr = reinterpret_cast<const SharedMemoryHeader*>(ptr);
    if (hdr->magic != 0x4F4B4C53) {
        munmap(ptr, total_size);
        close(fd);
        throw std::runtime_error("Invalid magic in shared memory segment: " + shm_name);
    }

    size_t num_cols = hdr->num_cols;
    size_t num_rows = hdr->num_rows;
    size_t header_size = align64(sizeof(SharedMemoryHeader));
    const uint8_t* byte_ptr = reinterpret_cast<const uint8_t*>(ptr);
    const SharedColumnDesc* descs = reinterpret_cast<const SharedColumnDesc*>(byte_ptr + header_size);

    std::vector<std::shared_ptr<Column>> cols;
    for (size_t c = 0; c < num_cols; ++c) {
        std::string col_name(descs[c].name);
        DataType type = static_cast<DataType>(descs[c].type);
        const void* col_data = byte_ptr + descs[c].offset_bytes;

        // Zero-copy wrap or fast slice
        if (type == DataType::Float64) {
            std::vector<double> v(num_rows);
            std::memcpy(v.data(), col_data, descs[c].length_bytes);
            cols.push_back(Column::from_vector<double>(v, DeviceType::CPU, col_name));
        } else if (type == DataType::Float32) {
            std::vector<float> v(num_rows);
            std::memcpy(v.data(), col_data, descs[c].length_bytes);
            cols.push_back(Column::from_vector<float>(v, DeviceType::CPU, col_name));
        } else if (type == DataType::Int32) {
            std::vector<int32_t> v(num_rows);
            std::memcpy(v.data(), col_data, descs[c].length_bytes);
            cols.push_back(Column::from_vector<int32_t>(v, DeviceType::CPU, col_name));
        } else if (type == DataType::Int64) {
            std::vector<int64_t> v(num_rows);
            std::memcpy(v.data(), col_data, descs[c].length_bytes);
            cols.push_back(Column::from_vector<int64_t>(v, DeviceType::CPU, col_name));
        }
    }

    auto shm_table = std::make_shared<SharedMemoryTable>();
    shm_table->name_ = shm_name;
    shm_table->shm_fd_ = fd;
    shm_table->mapped_ptr_ = ptr;
    shm_table->size_bytes_ = total_size;
    shm_table->is_owner_ = false;
    shm_table->table_ = Table::create(cols);

    return shm_table;
}

void SharedMemoryTable::unlink(const std::string& name) {
    std::string shm_name = (name[0] == '/') ? name : ("/" + name);
    shm_unlink(shm_name.c_str());
}

// ==============================================================================
// SharedMemoryRingBuffer Implementation
// ==============================================================================

SharedMemoryRingBuffer::SharedMemoryRingBuffer(const std::string& name, size_t capacity_bytes, bool create_new)
    : is_owner_(create_new) {
    if (name.find("..") != std::string::npos) {
        throw std::invalid_argument("Invalid shared memory name: directory traversal detected");
    }
    name_ = (name[0] == '/') ? name : ("/" + name);
    size_bytes_ = align64(sizeof(RingBufferHeader)) + align64(capacity_bytes);

    if (create_new) {
        shm_unlink(name_.c_str());
        shm_fd_ = shm_open(name_.c_str(), O_CREAT | O_RDWR, 0600);
        if (shm_fd_ < 0) throw std::runtime_error("shm_open ringbuffer failed");
        if (ftruncate(shm_fd_, size_bytes_) < 0) throw std::runtime_error("ftruncate ringbuffer failed");

        mapped_ptr_ = mmap(nullptr, size_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd_, 0);
        if (mapped_ptr_ == MAP_FAILED) throw std::runtime_error("mmap ringbuffer failed");

        header_ = reinterpret_cast<RingBufferHeader*>(mapped_ptr_);
        header_->write_pos.store(0);
        header_->read_pos.store(0);
        header_->capacity = capacity_bytes;
        buffer_data_ = reinterpret_cast<uint8_t*>(mapped_ptr_) + align64(sizeof(RingBufferHeader));
    } else {
        shm_fd_ = shm_open(name_.c_str(), O_RDWR, 0600);
        if (shm_fd_ < 0) throw std::runtime_error("shm_open ringbuffer attach failed");

        mapped_ptr_ = mmap(nullptr, size_bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd_, 0);
        if (mapped_ptr_ == MAP_FAILED) throw std::runtime_error("mmap ringbuffer attach failed");

        header_ = reinterpret_cast<RingBufferHeader*>(mapped_ptr_);
        buffer_data_ = reinterpret_cast<uint8_t*>(mapped_ptr_) + align64(sizeof(RingBufferHeader));
    }
}

SharedMemoryRingBuffer::~SharedMemoryRingBuffer() {
    if (mapped_ptr_ && mapped_ptr_ != MAP_FAILED) {
        munmap(mapped_ptr_, size_bytes_);
    }
    if (shm_fd_ >= 0) {
        close(shm_fd_);
    }
    if (is_owner_) {
        shm_unlink(name_.c_str());
    }
}

size_t SharedMemoryRingBuffer::available_read() const {
    uint64_t w = header_->write_pos.load(std::memory_order_acquire);
    uint64_t r = header_->read_pos.load(std::memory_order_acquire);
    return static_cast<size_t>(w - r);
}

size_t SharedMemoryRingBuffer::available_write() const {
    return static_cast<size_t>(header_->capacity - available_read());
}

bool SharedMemoryRingBuffer::push(const void* data, size_t bytes) {
    if (available_write() < bytes) {
        return false; // Buffer full
    }
    uint64_t w = header_->write_pos.load(std::memory_order_relaxed);
    size_t cap = header_->capacity;
    size_t offset = w % cap;

    const uint8_t* src = reinterpret_cast<const uint8_t*>(data);
    size_t first_part = std::min(bytes, cap - offset);
    std::memcpy(buffer_data_ + offset, src, first_part);
    if (bytes > first_part) {
        std::memcpy(buffer_data_, src + first_part, bytes - first_part);
    }

    header_->write_pos.fetch_add(bytes, std::memory_order_release);
    return true;
}

bool SharedMemoryRingBuffer::pop(void* out_data, size_t bytes) {
    if (available_read() < bytes) {
        return false; // Not enough data
    }
    uint64_t r = header_->read_pos.load(std::memory_order_relaxed);
    size_t cap = header_->capacity;
    size_t offset = r % cap;

    uint8_t* dst = reinterpret_cast<uint8_t*>(out_data);
    size_t first_part = std::min(bytes, cap - offset);
    std::memcpy(dst, buffer_data_ + offset, first_part);
    if (bytes > first_part) {
        std::memcpy(dst + first_part, buffer_data_, bytes - first_part);
    }

    header_->read_pos.fetch_add(bytes, std::memory_order_release);
    return true;
}

void SharedMemoryRingBuffer::unlink(const std::string& name) {
    std::string shm_name = (name[0] == '/') ? name : ("/" + name);
    shm_unlink(shm_name.c_str());
}

} // namespace ipc
} // namespace openkl
