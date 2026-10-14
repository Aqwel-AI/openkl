#include "openkl/ai/dl_loader.hpp"
#include <algorithm>
#include <numeric>
#include <cstring>
#include <stdexcept>

namespace openkl {
namespace dl {

namespace {

inline float extract_float(const std::shared_ptr<Column>& col, size_t idx) {
    if (!col || idx >= col->size()) return 0.0f;
    switch (col->type()) {
        case DataType::Float32:
            return col->data<float>()[idx];
        case DataType::Float64:
            return static_cast<float>(col->data<double>()[idx]);
        case DataType::Int64:
            return static_cast<float>(col->data<int64_t>()[idx]);
        case DataType::Int32:
            return static_cast<float>(col->data<int32_t>()[idx]);
        case DataType::UInt8:
        case DataType::Bool:
            return static_cast<float>(col->data<uint8_t>()[idx]);
        default:
            return 0.0f;
    }
}

} // anonymous namespace

DataLoaderEngine::DataLoaderEngine(std::shared_ptr<Table> table, DataLoaderConfig config)
    : table_(std::move(table)), config_(std::move(config)) {
    if (!table_) {
        throw std::invalid_argument("DataLoaderEngine requires a valid Table pointer");
    }

    // Resolve feature columns
    if (!config_.feature_columns.empty()) {
        for (const auto& col_name : config_.feature_columns) {
            if (!table_->has_column(col_name)) {
                throw std::invalid_argument("Feature column '" + col_name + "' not found in table");
            }
            feature_cols_.push_back(table_->get_column(col_name));
        }
    } else {
        // Auto-detect all numeric columns except label_column
        for (size_t c = 0; c < table_->num_columns(); ++c) {
            auto col = table_->get_column(c);
            if (col->name() == config_.label_column) continue;
            DataType t = col->type();
            if (t == DataType::Float32 || t == DataType::Float64 ||
                t == DataType::Int32 || t == DataType::Int64 ||
                t == DataType::UInt8 || t == DataType::Bool) {
                feature_cols_.push_back(col);
            }
        }
    }

    if (feature_cols_.empty()) {
        throw std::invalid_argument("No numeric feature columns found for DataLoaderEngine");
    }

    // Resolve label column
    if (!config_.label_column.empty()) {
        if (!table_->has_column(config_.label_column)) {
            throw std::invalid_argument("Label column '" + config_.label_column + "' not found in table");
        }
        label_col_ = table_->get_column(config_.label_column);
    }

    reset(0);
}

DataLoaderEngine::~DataLoaderEngine() {
    stop_async_prefetch();
}

void DataLoaderEngine::reset(uint64_t epoch) {
    stop_async_prefetch();

    size_t total_rows = table_->num_rows();
    std::vector<size_t> all_indices(total_rows);
    std::iota(all_indices.begin(), all_indices.end(), 0);

    // Deterministic shuffle with epoch offset
    if (config_.shuffle && total_rows > 1) {
        std::mt19937_64 rng(config_.seed + epoch);
        std::shuffle(all_indices.begin(), all_indices.end(), rng);
    }

    // Distributed Data Parallel (DDP) sharding across ranks
    row_indices_.clear();
    if (config_.world_size > 1) {
        for (size_t i = 0; i < all_indices.size(); ++i) {
            if (i % config_.world_size == config_.rank) {
                row_indices_.push_back(all_indices[i]);
            }
        }
    } else {
        row_indices_ = std::move(all_indices);
    }

    // Drop last incomplete batch if requested
    if (config_.drop_last && config_.batch_size > 0 && !row_indices_.empty()) {
        size_t remainder = row_indices_.size() % config_.batch_size;
        if (remainder > 0) {
            row_indices_.resize(row_indices_.size() - remainder);
        }
    }

    total_sharded_samples_ = row_indices_.size();
    current_cursor_ = 0;

    stats_.total_batches = 0;
    stats_.total_samples = 0;
    stats_.total_load_time_ms = 0.0;
    stats_.throughput_samples_per_sec = 0.0;
    stats_.throughput_gb_per_sec = 0.0;
}

size_t DataLoaderEngine::num_batches() const {
    if (config_.batch_size == 0 || total_sharded_samples_ == 0) return 0;
    if (config_.drop_last) {
        return total_sharded_samples_ / config_.batch_size;
    }
    return (total_sharded_samples_ + config_.batch_size - 1) / config_.batch_size;
}

BatchTensor DataLoaderEngine::generate_batch(size_t start_idx, size_t count, size_t batch_idx) {
    BatchTensor batch;
    batch.num_rows = count;
    batch.num_features = feature_cols_.size();
    batch.feature_type = DataType::Float32;
    batch.batch_index = batch_idx;
    batch.is_last = (start_idx + count >= row_indices_.size());

    // 1. Allocate 64-byte SIMD-aligned contiguous feature buffer [count, num_features]
    size_t feat_bytes = count * batch.num_features * sizeof(float);
    batch.feature_buffer = Buffer::create(feat_bytes, DeviceType::CPU);
    float* feat_dst = batch.feature_buffer->as<float>();

    // 2. High-speed columnar-to-dense row-major projection
    size_t num_f = batch.num_features;
    for (size_t c = 0; c < num_f; ++c) {
        const auto& col = feature_cols_[c];
        DataType dt = col->type();

        if (dt == DataType::Float32) {
            const float* src = col->data<float>();
            for (size_t r = 0; r < count; ++r) {
                feat_dst[r * num_f + c] = src[row_indices_[start_idx + r]];
            }
        } else if (dt == DataType::Float64) {
            const double* src = col->data<double>();
            for (size_t r = 0; r < count; ++r) {
                feat_dst[r * num_f + c] = static_cast<float>(src[row_indices_[start_idx + r]]);
            }
        } else if (dt == DataType::Int64) {
            const int64_t* src = col->data<int64_t>();
            for (size_t r = 0; r < count; ++r) {
                feat_dst[r * num_f + c] = static_cast<float>(src[row_indices_[start_idx + r]]);
            }
        } else if (dt == DataType::Int32) {
            const int32_t* src = col->data<int32_t>();
            for (size_t r = 0; r < count; ++r) {
                feat_dst[r * num_f + c] = static_cast<float>(src[row_indices_[start_idx + r]]);
            }
        } else {
            for (size_t r = 0; r < count; ++r) {
                feat_dst[r * num_f + c] = extract_float(col, row_indices_[start_idx + r]);
            }
        }
    }

    // 3. Optional dense label tensor [count, 1]
    if (label_col_) {
        batch.label_dim = 1;
        batch.label_type = DataType::Float32;
        size_t lbl_bytes = count * sizeof(float);
        batch.label_buffer = Buffer::create(lbl_bytes, DeviceType::CPU);
        float* lbl_dst = batch.label_buffer->as<float>();

        DataType ldt = label_col_->type();
        if (ldt == DataType::Float32) {
            const float* src = label_col_->data<float>();
            for (size_t r = 0; r < count; ++r) {
                lbl_dst[r] = src[row_indices_[start_idx + r]];
            }
        } else if (ldt == DataType::Float64) {
            const double* src = label_col_->data<double>();
            for (size_t r = 0; r < count; ++r) {
                lbl_dst[r] = static_cast<float>(src[row_indices_[start_idx + r]]);
            }
        } else if (ldt == DataType::Int64) {
            const int64_t* src = label_col_->data<int64_t>();
            for (size_t r = 0; r < count; ++r) {
                lbl_dst[r] = static_cast<float>(src[row_indices_[start_idx + r]]);
            }
        } else if (ldt == DataType::Int32) {
            const int32_t* src = label_col_->data<int32_t>();
            for (size_t r = 0; r < count; ++r) {
                lbl_dst[r] = static_cast<float>(src[row_indices_[start_idx + r]]);
            }
        } else {
            for (size_t r = 0; r < count; ++r) {
                lbl_dst[r] = extract_float(label_col_, row_indices_[start_idx + r]);
            }
        }
    }

    return batch;
}

bool DataLoaderEngine::next_batch(BatchTensor& out_batch) {
    if (current_cursor_ >= row_indices_.size()) {
        return false;
    }

    auto t0 = std::chrono::high_resolution_clock::now();

    size_t count = std::min(config_.batch_size, row_indices_.size() - current_cursor_);
    size_t batch_idx = stats_.total_batches;
    out_batch = generate_batch(current_cursor_, count, batch_idx);
    current_cursor_ += count;

    auto t1 = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    stats_.total_batches++;
    stats_.total_samples += count;
    stats_.total_load_time_ms += ms;

    double sec = stats_.total_load_time_ms / 1000.0;
    if (sec > 1e-6) {
        stats_.throughput_samples_per_sec = static_cast<double>(stats_.total_samples) / sec;
        double total_bytes = static_cast<double>(stats_.total_samples * feature_cols_.size() * sizeof(float));
        stats_.throughput_gb_per_sec = (total_bytes / 1e9) / sec;
    }

    return true;
}

void DataLoaderEngine::start_async_prefetch() {
    if (is_prefetching_.load()) return;
    stop_prefetch_.store(false);
    is_prefetching_.store(true);
    prefetch_worker_ = std::make_unique<std::thread>(&DataLoaderEngine::worker_loop, this);
}

void DataLoaderEngine::stop_async_prefetch() {
    if (!is_prefetching_.load()) return;
    stop_prefetch_.store(true);
    queue_cv_producer_.notify_all();
    queue_cv_consumer_.notify_all();
    if (prefetch_worker_ && prefetch_worker_->joinable()) {
        prefetch_worker_->join();
    }
    prefetch_worker_.reset();
    is_prefetching_.store(false);
    std::lock_guard<std::mutex> lock(queue_mutex_);
    prefetch_queue_.clear();
}

void DataLoaderEngine::worker_loop() {
    size_t queue_depth = std::max<size_t>(1, config_.prefetch_factor);
    size_t cursor = current_cursor_;
    size_t batch_idx = stats_.total_batches;

    while (!stop_prefetch_.load() && cursor < row_indices_.size()) {
        size_t count = std::min(config_.batch_size, row_indices_.size() - cursor);
        BatchTensor b = generate_batch(cursor, count, batch_idx++);
        cursor += count;

        std::unique_lock<std::mutex> lock(queue_mutex_);
        queue_cv_producer_.wait(lock, [&]() {
            return stop_prefetch_.load() || prefetch_queue_.size() < queue_depth;
        });

        if (stop_prefetch_.load()) break;

        prefetch_queue_.push_back(std::move(b));
        queue_cv_consumer_.notify_one();
    }
}

bool DataLoaderEngine::pop_prefetched_batch(BatchTensor& out_batch, int timeout_ms) {
    if (!is_prefetching_.load()) {
        start_async_prefetch();
    }

    std::unique_lock<std::mutex> lock(queue_mutex_);
    bool available = queue_cv_consumer_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&]() {
        return !prefetch_queue_.empty() || stop_prefetch_.load() || current_cursor_ >= row_indices_.size();
    });

    if (!available || prefetch_queue_.empty()) {
        return false;
    }

    out_batch = std::move(prefetch_queue_.front());
    prefetch_queue_.pop_front();
    current_cursor_ += out_batch.num_rows;
    stats_.total_batches++;
    stats_.total_samples += out_batch.num_rows;

    queue_cv_producer_.notify_one();
    return true;
}

DataLoaderStats DataLoaderEngine::get_stats() const {
    return stats_;
}

} // namespace dl
} // namespace openkl
