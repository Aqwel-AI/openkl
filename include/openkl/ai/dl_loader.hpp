#pragma once

#include "openkl/core/table.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/buffer.hpp"
#include "openkl/core/types.hpp"
#include <string>
#include <vector>
#include <memory>
#include <deque>
#include <mutex>
#include <thread>
#include <condition_variable>
#include <atomic>
#include <random>
#include <chrono>

namespace openkl {
namespace dl {

// ==============================================================================
// Dense Contiguous Batch Tensor Structure
// ==============================================================================
struct BatchTensor {
    // 2D Row-major dense feature tensor [num_rows, num_features]
    std::shared_ptr<Buffer> feature_buffer = nullptr;
    size_t num_rows = 0;
    size_t num_features = 0;
    DataType feature_type = DataType::Float32;

    // Optional 1D/2D label tensor [num_rows, label_dim]
    std::shared_ptr<Buffer> label_buffer = nullptr;
    size_t label_dim = 1;
    DataType label_type = DataType::Float32;

    size_t batch_index = 0;
    bool is_last = false;

    // Zero-copy pointer accessors
    const float* feature_ptr() const {
        return feature_buffer ? feature_buffer->as<float>() : nullptr;
    }
    float* feature_ptr() {
        return feature_buffer ? feature_buffer->as<float>() : nullptr;
    }

    const float* label_ptr() const {
        return label_buffer ? label_buffer->as<float>() : nullptr;
    }
    float* label_ptr() {
        return label_buffer ? label_buffer->as<float>() : nullptr;
    }

    size_t feature_bytes() const {
        return num_rows * num_features * sizeof(float);
    }
    size_t label_bytes() const {
        return num_rows * label_dim * sizeof(float);
    }
};

// ==============================================================================
// DataLoader Configuration
// ==============================================================================
struct DataLoaderConfig {
    size_t batch_size = 256;
    std::vector<std::string> feature_columns;
    std::string label_column = "";
    bool shuffle = false;
    uint64_t seed = 42;
    bool drop_last = false;
    size_t prefetch_factor = 2; // Depth of circular async double-buffering queue
    size_t rank = 0;           // Multi-GPU DDP Rank
    size_t world_size = 1;     // Multi-GPU DDP World Size
    DeviceType device = DeviceType::CPU;
};

// ==============================================================================
// High-Speed DataLoader Telemetry
// ==============================================================================
struct DataLoaderStats {
    uint64_t total_batches = 0;
    uint64_t total_samples = 0;
    double total_load_time_ms = 0.0;
    double throughput_samples_per_sec = 0.0;
    double throughput_gb_per_sec = 0.0;
};

// ==============================================================================
// High-Performance Zero-Copy DataLoader Engine
// ==============================================================================
class DataLoaderEngine {
public:
    DataLoaderEngine(std::shared_ptr<Table> table, DataLoaderConfig config);
    ~DataLoaderEngine();

    // Prepare iteration for a new epoch (shuffling & distributed sharding)
    void reset(uint64_t epoch = 0);

    // Synchronous zero-copy next batch retrieval
    bool next_batch(BatchTensor& out_batch);

    // Asynchronous double-buffered prefetching worker
    void start_async_prefetch();
    void stop_async_prefetch();
    bool pop_prefetched_batch(BatchTensor& out_batch, int timeout_ms = 5000);

    // Inspection
    size_t num_batches() const;
    size_t total_samples() const { return total_sharded_samples_; }
    size_t num_features() const { return feature_cols_.size(); }
    const DataLoaderConfig& config() const { return config_; }
    DataLoaderStats get_stats() const;

private:
    BatchTensor generate_batch(size_t start_idx, size_t count, size_t batch_idx);
    void worker_loop();

    std::shared_ptr<Table> table_;
    DataLoaderConfig config_;
    std::vector<size_t> row_indices_;
    size_t current_cursor_ = 0;
    size_t total_sharded_samples_ = 0;

    std::vector<std::shared_ptr<Column>> feature_cols_;
    std::shared_ptr<Column> label_col_ = nullptr;

    // Prefetch queue synchronization
    std::deque<BatchTensor> prefetch_queue_;
    std::mutex queue_mutex_;
    std::condition_variable queue_cv_producer_;
    std::condition_variable queue_cv_consumer_;
    std::atomic<bool> stop_prefetch_{false};
    std::atomic<bool> is_prefetching_{false};
    std::unique_ptr<std::thread> prefetch_worker_;

    DataLoaderStats stats_;
};

} // namespace dl
} // namespace openkl
