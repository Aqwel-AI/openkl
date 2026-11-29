#include "openkl/multimodal/dataloader.hpp"
#include <random>
#include <algorithm>
#include <stdexcept>
#include <cstring>

namespace openkl {
namespace multimodal {

TensorDataset::TensorDataset(const std::unordered_map<std::string, std::shared_ptr<NDArray>>& tensors)
    : tensors_(tensors) {
    if (tensors_.empty()) {
        size_ = 0;
        return;
    }

    size_t first_n = 0;
    bool is_first = true;

    for (const auto& kv : tensors_) {
        if (!kv.second) throw std::invalid_argument("Tensor is null: " + kv.first);
        const auto& s = kv.second->shape();
        if (s.empty()) throw std::invalid_argument("Tensor shape cannot be empty: " + kv.first);
        size_t n = static_cast<size_t>(s[0]);
        if (is_first) {
            first_n = n;
            is_first = false;
        } else if (n != first_n) {
            throw std::invalid_argument("Tensors must have matching batch dimension 0: " + kv.first);
        }
    }
    size_ = first_n;
}

MultiModalSample TensorDataset::get_item(size_t index) const {
    if (index >= size_) {
        throw std::out_of_range("Dataset index out of bounds: " + std::to_string(index));
    }

    MultiModalSample sample;
    for (const auto& kv : tensors_) {
        const auto& full_shape = kv.second->shape();
        std::vector<int64_t> sample_shape(full_shape.begin() + 1, full_shape.end());

        int64_t stride_elements = 1;
        for (auto d : sample_shape) stride_elements *= d;

        auto item_tensor = NDArray::create(sample_shape, kv.second->dtype());
        const char* src_bytes = static_cast<const char*>(kv.second->raw_data());
        char* dst_bytes = static_cast<char*>(item_tensor->raw_data());

        size_t elem_size = data_type_size(kv.second->dtype());
        size_t sample_bytes = static_cast<size_t>(stride_elements) * elem_size;
        size_t offset = index * sample_bytes;

        std::memcpy(dst_bytes, src_bytes + offset, sample_bytes);
        sample.tensors[kv.first] = item_tensor;
    }
    return sample;
}

DataLoader::DataLoader(std::shared_ptr<Dataset> dataset, const DataLoaderConfig& config)
    : dataset_(dataset), config_(config) {
    if (!dataset_) throw std::invalid_argument("Dataset cannot be null");
    if (config_.batch_size == 0) throw std::invalid_argument("batch_size must be > 0");

    size_t N = dataset_->size();
    if (config_.drop_last) {
        num_batches_ = N / config_.batch_size;
    } else {
        num_batches_ = (N + config_.batch_size - 1) / config_.batch_size;
    }

    indices_.resize(N);
    for (size_t i = 0; i < N; ++i) indices_[i] = i;

    if (config_.shuffle) {
        std::mt19937_64 rng(config_.seed);
        std::shuffle(indices_.begin(), indices_.end(), rng);
    }

    stop_worker_ = false;
    current_batch_idx_ = 0;
    worker_thread_ = std::thread(&DataLoader::worker_loop, this);
}

DataLoader::~DataLoader() {
    stop_worker_ = true;
    cv_not_full_.notify_all();
    cv_not_empty_.notify_all();
    if (worker_thread_.joinable()) {
        worker_thread_.join();
    }
}

void DataLoader::reset() {
    {
        std::unique_lock<std::mutex> lock(queue_mutex_);
        epoch_id_++;
        current_batch_idx_ = 0;
        batches_yielded_ = 0;
        while (!prefetch_queue_.empty()) prefetch_queue_.pop();
        if (config_.shuffle) {
            std::mt19937_64 rng(config_.seed + epoch_id_);
            std::shuffle(indices_.begin(), indices_.end(), rng);
        }
    }
    cv_not_full_.notify_all();
}

bool DataLoader::has_next() {
    std::unique_lock<std::mutex> lock(queue_mutex_);
    return batches_yielded_ < num_batches_;
}

MultiModalSample DataLoader::next_batch() {
    std::unique_lock<std::mutex> lock(queue_mutex_);
    cv_not_empty_.wait(lock, [this] {
        return !prefetch_queue_.empty() || stop_worker_;
    });

    if (prefetch_queue_.empty() || batches_yielded_ >= num_batches_) {
        throw std::out_of_range("No more batches available in DataLoader");
    }

    MultiModalSample batch = std::move(prefetch_queue_.front());
    prefetch_queue_.pop();
    batches_yielded_++;
    cv_not_full_.notify_one();
    return batch;
}

void DataLoader::worker_loop() {
    while (!stop_worker_) {
        std::vector<size_t> batch_indices;
        size_t cur_epoch = 0;
        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            cv_not_full_.wait(lock, [this] {
                return (prefetch_queue_.size() < config_.prefetch_batches && current_batch_idx_ < num_batches_) || stop_worker_;
            });

            if (stop_worker_) break;

            if (current_batch_idx_ >= num_batches_) {
                cv_not_full_.wait(lock, [this] {
                    return current_batch_idx_ < num_batches_ || stop_worker_;
                });
                if (stop_worker_) break;
            }

            cur_epoch = epoch_id_;
            size_t start_idx = current_batch_idx_ * config_.batch_size;
            size_t end_idx = std::min(start_idx + config_.batch_size, dataset_->size());
            batch_indices.assign(indices_.begin() + start_idx, indices_.begin() + end_idx);
            current_batch_idx_++;
        }

        MultiModalSample batch = collate_batch(batch_indices);

        {
            std::unique_lock<std::mutex> lock(queue_mutex_);
            if (!stop_worker_ && cur_epoch == epoch_id_) {
                prefetch_queue_.push(std::move(batch));
                cv_not_empty_.notify_one();
            }
        }
    }
}

MultiModalSample DataLoader::collate_batch(const std::vector<size_t>& batch_indices) {
    MultiModalSample batch;
    if (batch_indices.empty()) return batch;

    std::vector<MultiModalSample> samples;
    samples.reserve(batch_indices.size());
    for (size_t idx : batch_indices) {
        samples.push_back(dataset_->get_item(idx));
    }

    int64_t B = static_cast<int64_t>(samples.size());
    const auto& first = samples[0];

    // Collate each tensor key into a stacked tensor [B, d1, d2, ...]
    for (const auto& kv : first.tensors) {
        const std::string& key = kv.first;
        const auto& s_shape = kv.second->shape();
        std::vector<int64_t> b_shape;
        b_shape.push_back(B);
        b_shape.insert(b_shape.end(), s_shape.begin(), s_shape.end());

        auto stacked = NDArray::create(b_shape, kv.second->dtype());
        char* dst_ptr = static_cast<char*>(stacked->raw_data());
        size_t sample_bytes = kv.second->nbytes();

        for (size_t i = 0; i < samples.size(); ++i) {
            const char* src_ptr = static_cast<const char*>(samples[i].tensors[key]->raw_data());
            std::memcpy(dst_ptr + i * sample_bytes, src_ptr, sample_bytes);
        }
        batch.tensors[key] = stacked;
    }

    return batch;
}

} // namespace multimodal
} // namespace openkl
