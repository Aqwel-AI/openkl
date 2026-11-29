#pragma once

#include "openkl/core/types.hpp"
#include "openkl/compute/ndarray.hpp"
#include <string>
#include <vector>
#include <memory>
#include <future>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <cstdint>
#include <thread>
#include <exception>

namespace openkl {
namespace io {

struct DirectIOStats {
    uint64_t total_bytes_read = 0;
    uint64_t total_bytes_written = 0;
    uint64_t read_ops = 0;
    uint64_t write_ops = 0;
    uint64_t prefetch_hits = 0;
    double total_read_time_ms = 0.0;
    double total_write_time_ms = 0.0;
    double read_bandwidth_gbps = 0.0;
    double write_bandwidth_gbps = 0.0;
    bool direct_io_active = false;
};

struct DirectIOOptions {
    bool bypass_cache = true;              // F_NOCACHE (macOS) / O_DIRECT (Linux)
    size_t alignment = 4096;               // Sector/page alignment (4KB default)
    size_t queue_depth = 16;               // Async prefetch queue depth (1-64)
    size_t chunk_bytes = 16 * 1024 * 1024; // 16 MB default chunk size
    bool async_prefetch = true;            // Enable background prefetcher
};

class DirectAsyncTensorReader {
public:
    explicit DirectAsyncTensorReader(const std::string& filepath, const DirectIOOptions& options = {});
    ~DirectAsyncTensorReader();

    // Read tensor synchronously bypassing OS kernel buffer cache
    std::shared_ptr<NDArray> read_tensor(const std::vector<int64_t>& shape, DataType dtype, uint64_t offset_bytes = 0);

    // Read tensor asynchronously returning a future
    std::future<std::shared_ptr<NDArray>> read_tensor_async(const std::vector<int64_t>& shape, DataType dtype, uint64_t offset_bytes = 0);

    // Stream chunks with asynchronous queue-depth prefetching
    void start_stream(const std::vector<int64_t>& chunk_shape, DataType dtype, uint64_t start_offset = 0, int64_t total_chunks = -1);
    std::shared_ptr<NDArray> next_chunk();
    bool has_next_chunk() const;
    void stop_stream();

    uint64_t file_size() const { return file_size_; }
    DirectIOStats get_stats() const { std::lock_guard<std::mutex> lock(io_mutex_); return stats_; }
    void reset_stats() { std::lock_guard<std::mutex> lock(io_mutex_); stats_ = DirectIOStats(); stats_.direct_io_active = direct_active_; }
    bool is_direct_active() const { std::lock_guard<std::mutex> lock(io_mutex_); return direct_active_; }

private:
    void open_file();
    void close_file();
    void prefetch_worker_loop();

    std::string filepath_;
    DirectIOOptions options_;
    DirectIOStats stats_;
    int fd_ = -1;
    uint64_t file_size_ = 0;
    bool direct_active_ = false;
    mutable std::mutex io_mutex_;

    // Streaming state
    bool is_streaming_ = false;
    std::vector<int64_t> stream_chunk_shape_;
    DataType stream_dtype_ = DataType::Float32;
    size_t stream_chunk_bytes_ = 0;
    uint64_t stream_offset_ = 0;
    int64_t stream_chunks_remaining_ = 0;

    // Prefetch queue
    std::thread prefetch_thread_;
    std::atomic<bool> stop_prefetch_{false};
    bool prefetch_finished_ = false;
    std::exception_ptr prefetch_error_;
    std::queue<std::shared_ptr<NDArray>> prefetch_queue_;
    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::condition_variable space_cv_;
};

class DirectAsyncTensorWriter {
public:
    explicit DirectAsyncTensorWriter(const std::string& filepath, const DirectIOOptions& options = {});
    ~DirectAsyncTensorWriter();

    // Write tensor synchronously bypassing OS kernel buffer cache
    bool write_tensor(const NDArray& tensor, uint64_t offset_bytes = 0);

    // Write tensor asynchronously returning a future
    std::future<bool> write_tensor_async(std::shared_ptr<NDArray> tensor, uint64_t offset_bytes = 0);

    DirectIOStats get_stats() const { std::lock_guard<std::mutex> lock(io_mutex_); return stats_; }
    bool is_direct_active() const { std::lock_guard<std::mutex> lock(io_mutex_); return direct_active_; }

private:
    void open_file(bool truncate = true);
    void close_file();

    std::string filepath_;
    DirectIOOptions options_;
    DirectIOStats stats_;
    int fd_ = -1;
    bool direct_active_ = false;
    mutable std::mutex io_mutex_;
};

// Convenience helpers
std::shared_ptr<NDArray> read_tensor_direct(
    const std::string& filepath,
    const std::vector<int64_t>& shape,
    DataType dtype,
    uint64_t offset_bytes = 0,
    bool bypass_cache = true
);

bool write_tensor_direct(
    const std::string& filepath,
    const NDArray& tensor,
    uint64_t offset_bytes = 0,
    bool bypass_cache = true
);

} // namespace io
} // namespace openkl
