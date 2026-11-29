#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <queue>
#include <atomic>
#include "openkl/compute/ndarray.hpp"

namespace openkl {
namespace multimodal {

struct MultiModalSample {
    std::unordered_map<std::string, std::shared_ptr<NDArray>> tensors;
    std::unordered_map<std::string, int64_t> scalar_ints;
    std::unordered_map<std::string, double> scalar_floats;
    std::unordered_map<std::string, std::string> strings;
};

class Dataset {
public:
    virtual ~Dataset() = default;
    virtual size_t size() const = 0;
    virtual MultiModalSample get_item(size_t index) const = 0;
};

class TensorDataset : public Dataset {
public:
    TensorDataset(const std::unordered_map<std::string, std::shared_ptr<NDArray>>& tensors);
    size_t size() const override { return size_; }
    MultiModalSample get_item(size_t index) const override;

private:
    std::unordered_map<std::string, std::shared_ptr<NDArray>> tensors_;
    size_t size_ = 0;
};

struct DataLoaderConfig {
    size_t batch_size = 32;
    bool shuffle = false;
    bool drop_last = false;
    size_t prefetch_batches = 2;
    uint64_t seed = 42;
};

class DataLoader {
public:
    DataLoader(std::shared_ptr<Dataset> dataset, const DataLoaderConfig& config = DataLoaderConfig{});
    ~DataLoader();

    void reset();
    bool has_next();
    MultiModalSample next_batch();
    size_t num_batches() const { return num_batches_; }
    size_t batch_size() const { return config_.batch_size; }

private:
    void worker_loop();
    MultiModalSample collate_batch(const std::vector<size_t>& indices);

    std::shared_ptr<Dataset> dataset_;
    DataLoaderConfig config_;
    size_t num_batches_ = 0;
    size_t current_batch_idx_ = 0;
    size_t batches_yielded_ = 0;
    size_t epoch_id_ = 0;
    std::vector<size_t> indices_;

    // Asynchronous prefetch queue
    std::queue<MultiModalSample> prefetch_queue_;
    std::mutex queue_mutex_;
    std::condition_variable cv_not_full_;
    std::condition_variable cv_not_empty_;
    std::atomic<bool> stop_worker_{false};
    std::thread worker_thread_;
};

} // namespace multimodal
} // namespace openkl
