#include "openkl/io/direct_nvme_io.hpp"
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <cstring>
#include <chrono>
#include <stdexcept>
#include <iostream>
#include <limits>

namespace openkl {
namespace io {

static size_t get_element_size(DataType dt) {
    switch (dt) {
        case DataType::Float32: return 4;
        case DataType::Float64: return 8;
        case DataType::Int32:   return 4;
        case DataType::Int64:   return 8;
        case DataType::Int8:
        case DataType::UInt8:
        case DataType::Bool:    return 1;
        case DataType::Int16:
        case DataType::UInt16:
        case DataType::Float16:
        case DataType::BFloat16:return 2;
        case DataType::UInt32:  return 4;
        case DataType::UInt64:  return 8;
        default: throw std::invalid_argument("Direct tensor I/O: unsupported dtype");
    }
}

static size_t checked_bytes(const std::vector<int64_t>& shape, DataType dtype) {
    size_t bytes = get_element_size(dtype);
    for (auto dimension : shape) {
        if (dimension < 0 || (dimension && bytes > std::numeric_limits<size_t>::max() / static_cast<size_t>(dimension)))
            throw std::invalid_argument("Direct tensor I/O: invalid or overflowing shape");
        bytes *= static_cast<size_t>(dimension);
    }
    return bytes;
}

// ============================================================================
// DirectAsyncTensorReader
// ============================================================================

DirectAsyncTensorReader::DirectAsyncTensorReader(const std::string& filepath, const DirectIOOptions& options)
    : filepath_(filepath), options_(options) {
    open_file();
}

DirectAsyncTensorReader::~DirectAsyncTensorReader() {
    stop_stream();
    close_file();
}

void DirectAsyncTensorReader::open_file() {
    int flags = O_RDONLY;
#if defined(__linux__) && defined(O_DIRECT)
    if (options_.bypass_cache) {
        flags |= O_DIRECT;
    }
#endif
    fd_ = ::open(filepath_.c_str(), flags);
#if defined(__linux__) && defined(O_DIRECT)
    if (fd_ < 0 && (flags & O_DIRECT) && (errno == EINVAL || errno == EOPNOTSUPP)) {
        flags &= ~O_DIRECT;
        fd_ = ::open(filepath_.c_str(), flags);
    }
#endif
    if (fd_ < 0) {
        throw std::runtime_error("DirectAsyncTensorReader: failed to open file " + filepath_ + " (" + std::strerror(errno) + ")");
    }

#if defined(__APPLE__)
    if (options_.bypass_cache) {
        if (::fcntl(fd_, F_NOCACHE, 1) == 0) {
            direct_active_ = true;
        }
    }
#elif defined(__linux__)
    direct_active_ = (flags & O_DIRECT) != 0;
#endif

    struct stat st;
    if (::fstat(fd_, &st) == 0) {
        file_size_ = static_cast<uint64_t>(st.st_size);
    }
    stats_.direct_io_active = direct_active_;
}

void DirectAsyncTensorReader::close_file() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

std::shared_ptr<NDArray> DirectAsyncTensorReader::read_tensor(
    const std::vector<int64_t>& shape, DataType dtype, uint64_t offset_bytes) {
    std::lock_guard<std::mutex> io_lock(io_mutex_);
    if (fd_ < 0) {
        throw std::runtime_error("DirectAsyncTensorReader: file is not open");
    }

    size_t total_bytes = checked_bytes(shape, dtype);
    if (offset_bytes > file_size_ || total_bytes > file_size_ - offset_bytes)
        throw std::runtime_error("Direct tensor read extends beyond end of file");

    auto tensor = NDArray::create(shape, dtype, DeviceType::CPU);
    char* dst = reinterpret_cast<char*>(tensor->raw_data());

    auto t_start = std::chrono::high_resolution_clock::now();

    size_t bytes_read = 0;
    while (bytes_read < total_bytes) {
        ssize_t n = ::pread(fd_, dst + bytes_read, total_bytes - bytes_read, offset_bytes + bytes_read);
        if (n <= 0) {
#if defined(__linux__) && defined(O_DIRECT)
            if (n < 0 && errno == EINVAL && direct_active_) {
                int buffered = ::open(filepath_.c_str(), O_RDONLY);
                if (buffered < 0) throw std::runtime_error("Direct tensor read: buffered fallback failed");
                ::close(fd_);
                fd_ = buffered;
                direct_active_ = stats_.direct_io_active = false;
                continue;
            }
#endif
            if (n < 0 && (errno == EAGAIN || errno == EINTR)) {
                continue;
            }
            throw std::runtime_error(n == 0 ? "Direct tensor read: unexpected EOF" : std::string("Direct tensor read failed: ") + std::strerror(errno));
        }
        bytes_read += static_cast<size_t>(n);
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    // Update telemetry
    stats_.total_bytes_read += bytes_read;
    stats_.read_ops += 1;
    stats_.total_read_time_ms += ms;
    if (stats_.total_read_time_ms > 0.0) {
        double sec = stats_.total_read_time_ms / 1000.0;
        stats_.read_bandwidth_gbps = (static_cast<double>(stats_.total_bytes_read) / (1024.0 * 1024.0 * 1024.0)) / sec;
    }

    return tensor;
}

std::future<std::shared_ptr<NDArray>> DirectAsyncTensorReader::read_tensor_async(
    const std::vector<int64_t>& shape, DataType dtype, uint64_t offset_bytes) {
    return std::async(std::launch::async, [this, shape, dtype, offset_bytes]() {
        return this->read_tensor(shape, dtype, offset_bytes);
    });
}

void DirectAsyncTensorReader::start_stream(
    const std::vector<int64_t>& chunk_shape, DataType dtype, uint64_t start_offset, int64_t total_chunks) {
    stop_stream();

    is_streaming_ = true;
    stream_chunk_shape_ = chunk_shape;
    stream_dtype_ = dtype;

    stream_chunk_bytes_ = checked_bytes(chunk_shape, dtype);
    if (!stream_chunk_bytes_) throw std::invalid_argument("Direct tensor stream requires nonempty chunks");
    stream_offset_ = start_offset;
    stream_chunks_remaining_ = total_chunks;

    if (stream_chunks_remaining_ < 0) {
        if (file_size_ > start_offset && stream_chunk_bytes_ > 0) {
            stream_chunks_remaining_ = static_cast<int64_t>((file_size_ - start_offset) / stream_chunk_bytes_);
        } else {
            stream_chunks_remaining_ = 0;
        }
    }

    stop_prefetch_.store(false);
    prefetch_finished_ = false;
    prefetch_error_ = nullptr;
    prefetch_thread_ = std::thread(&DirectAsyncTensorReader::prefetch_worker_loop, this);
}

void DirectAsyncTensorReader::prefetch_worker_loop() {
    size_t max_depth = std::max<size_t>(1, std::min<size_t>(options_.queue_depth, 64));

    while (!stop_prefetch_.load() && stream_chunks_remaining_ > 0) {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        space_cv_.wait(lock, [&]() {
            return stop_prefetch_.load() || prefetch_queue_.size() < max_depth;
        });

        if (stop_prefetch_.load() || stream_chunks_remaining_ <= 0) {
            break;
        }

        uint64_t current_offset = stream_offset_;
        stream_offset_ += stream_chunk_bytes_;
        stream_chunks_remaining_--;
        lock.unlock();

        // Read chunk directly from NVMe
        std::shared_ptr<NDArray> chunk;
        try {
            chunk = read_tensor(stream_chunk_shape_, stream_dtype_, current_offset);
        } catch (...) {
            std::lock_guard<std::mutex> error_lock(queue_mutex_);
            prefetch_error_ = std::current_exception();
            break;
        }

        lock.lock();
        prefetch_queue_.push(chunk);
        lock.unlock();
        queue_cv_.notify_one();
    }
    {
        std::lock_guard<std::mutex> lock(queue_mutex_);
        prefetch_finished_ = true;
    }
    queue_cv_.notify_all();
}

std::shared_ptr<NDArray> DirectAsyncTensorReader::next_chunk() {
    std::unique_lock<std::mutex> lock(queue_mutex_);
    queue_cv_.wait(lock, [&]() {
        return !prefetch_queue_.empty() || stop_prefetch_.load() || prefetch_finished_;
    });

    if (prefetch_queue_.empty()) {
        if (prefetch_error_) std::rethrow_exception(prefetch_error_);
        return nullptr;
    }

    auto item = prefetch_queue_.front();
    prefetch_queue_.pop();
    {
        std::lock_guard<std::mutex> io_lock(io_mutex_);
        stats_.prefetch_hits++;
    }

    lock.unlock();
    space_cv_.notify_one();

    return item;
}

bool DirectAsyncTensorReader::has_next_chunk() const {
    std::lock_guard<std::mutex> lock(queue_mutex_);
    return !prefetch_queue_.empty() || prefetch_error_ || (!prefetch_finished_ && !stop_prefetch_.load());
}

void DirectAsyncTensorReader::stop_stream() {
    if (is_streaming_) {
        stop_prefetch_.store(true);
        space_cv_.notify_all();
        queue_cv_.notify_all();
        if (prefetch_thread_.joinable()) {
            prefetch_thread_.join();
        }

        std::lock_guard<std::mutex> lock(queue_mutex_);
        while (!prefetch_queue_.empty()) {
            prefetch_queue_.pop();
        }
        prefetch_error_ = nullptr;
        prefetch_finished_ = true;
        is_streaming_ = false;
    }
}

// ============================================================================
// DirectAsyncTensorWriter
// ============================================================================

DirectAsyncTensorWriter::DirectAsyncTensorWriter(const std::string& filepath, const DirectIOOptions& options)
    : filepath_(filepath), options_(options) {
    open_file(false);
}

DirectAsyncTensorWriter::~DirectAsyncTensorWriter() {
    close_file();
}

void DirectAsyncTensorWriter::open_file(bool truncate) {
    int flags = O_RDWR | O_CREAT;
    if (truncate) {
        flags |= O_TRUNC;
    }
#if defined(__linux__) && defined(O_DIRECT)
    if (options_.bypass_cache) {
        flags |= O_DIRECT;
    }
#endif
    fd_ = ::open(filepath_.c_str(), flags, 0666);
#if defined(__linux__) && defined(O_DIRECT)
    if (fd_ < 0 && (flags & O_DIRECT) && (errno == EINVAL || errno == EOPNOTSUPP)) {
        flags &= ~O_DIRECT;
        fd_ = ::open(filepath_.c_str(), flags, 0666);
    }
#endif
    if (fd_ < 0) {
        throw std::runtime_error("DirectAsyncTensorWriter: failed to open file " + filepath_ + " (" + std::strerror(errno) + ")");
    }

#if defined(__APPLE__)
    if (options_.bypass_cache) {
        if (::fcntl(fd_, F_NOCACHE, 1) == 0) {
            direct_active_ = true;
        }
    }
#elif defined(__linux__)
    direct_active_ = (flags & O_DIRECT) != 0;
#endif

    stats_.direct_io_active = direct_active_;
}

void DirectAsyncTensorWriter::close_file() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

bool DirectAsyncTensorWriter::write_tensor(const NDArray& tensor, uint64_t offset_bytes) {
    std::lock_guard<std::mutex> io_lock(io_mutex_);
    if (fd_ < 0) {
        open_file(false);
    }

    auto contiguous = tensor.to_device(DeviceType::CPU)->ascontiguousarray();
    size_t total_bytes = checked_bytes(contiguous->shape(), contiguous->dtype());
    if (offset_bytes > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) || total_bytes > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - offset_bytes)
        throw std::invalid_argument("Direct tensor write offset overflows file range");
    const char* src = reinterpret_cast<const char*>(contiguous->raw_data());

    auto t_start = std::chrono::high_resolution_clock::now();

    size_t written = 0;
    while (written < total_bytes) {
        ssize_t n = ::pwrite(fd_, src + written, total_bytes - written, offset_bytes + written);
        if (n <= 0) {
#if defined(__linux__) && defined(O_DIRECT)
            if (n < 0 && errno == EINVAL && direct_active_) {
                int buffered = ::open(filepath_.c_str(), O_RDWR);
                if (buffered < 0) return false;
                ::close(fd_);
                fd_ = buffered;
                direct_active_ = stats_.direct_io_active = false;
                continue;
            }
#endif
            if (n < 0 && (errno == EAGAIN || errno == EINTR)) {
                continue;
            }
            return false;
        }
        written += static_cast<size_t>(n);
    }

    auto t_end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    stats_.total_bytes_written += written;
    stats_.write_ops += 1;
    stats_.total_write_time_ms += ms;
    if (stats_.total_write_time_ms > 0.0) {
        double sec = stats_.total_write_time_ms / 1000.0;
        stats_.write_bandwidth_gbps = (static_cast<double>(stats_.total_bytes_written) / (1024.0 * 1024.0 * 1024.0)) / sec;
    }

    return written == total_bytes;
}

std::future<bool> DirectAsyncTensorWriter::write_tensor_async(
    std::shared_ptr<NDArray> tensor, uint64_t offset_bytes) {
    return std::async(std::launch::async, [this, tensor, offset_bytes]() {
        if (!tensor) return false;
        return this->write_tensor(*tensor, offset_bytes);
    });
}

// Convenience helpers
std::shared_ptr<NDArray> read_tensor_direct(
    const std::string& filepath,
    const std::vector<int64_t>& shape,
    DataType dtype,
    uint64_t offset_bytes,
    bool bypass_cache) {
    DirectIOOptions opts;
    opts.bypass_cache = bypass_cache;
    DirectAsyncTensorReader reader(filepath, opts);
    return reader.read_tensor(shape, dtype, offset_bytes);
}

bool write_tensor_direct(
    const std::string& filepath,
    const NDArray& tensor,
    uint64_t offset_bytes,
    bool bypass_cache) {
    DirectIOOptions opts;
    opts.bypass_cache = bypass_cache;
    DirectAsyncTensorWriter writer(filepath, opts);
    return writer.write_tensor(tensor, offset_bytes);
}

} // namespace io
} // namespace openkl
