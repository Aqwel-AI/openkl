#pragma once

#include "openkl/core/types.hpp"
#include <cstddef>
#include <memory>

#include <functional>
#include <atomic>
#include <mutex>
#include <vector>
#include "openkl/device/completion.hpp"

namespace openkl {

class Buffer {
public:
    Buffer(size_t size_in_bytes, DeviceType device = DeviceType::CPU);
    ~Buffer();

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;

    void* data() { if (pending_.load(std::memory_order_acquire)) synchronize(); return data_; }
    const void* data() const { if (pending_.load(std::memory_order_acquire)) synchronize(); return data_; }
    // Backend submission only: callers must establish dependencies explicitly.
    void* device_data() const noexcept { return data_; }
    void add_completion(std::shared_ptr<Completion> completion);
    void synchronize(const std::shared_ptr<Completion>& except = {}) const;
    std::vector<std::shared_ptr<Completion>> dependencies() const {
        std::lock_guard<std::mutex> lock(completion_mutex_);
        return completions_;
    }

    template<typename T>
    T* as() {
        return reinterpret_cast<T*>(data());
    }

    template<typename T>
    const T* as() const {
        return reinterpret_cast<const T*>(data());
    }

    size_t size() const noexcept { return size_; }
    DeviceType device() const noexcept { return device_; }
    void* native_handle() const noexcept { return native_handle_; }

    static std::shared_ptr<Buffer> create(size_t size_in_bytes, DeviceType device = DeviceType::CPU);
    static std::shared_ptr<Buffer> from_data(const void* src, size_t size_in_bytes, DeviceType device = DeviceType::CPU);
    static std::shared_ptr<Buffer> from_unowned(void* ptr, size_t size_in_bytes, DeviceType device = DeviceType::CPU, std::function<void()> deleter = nullptr);

private:
    void allocate();
    void deallocate();

    void* data_ = nullptr;
    size_t size_ = 0;
    DeviceType device_ = DeviceType::CPU;
    void* native_handle_ = nullptr; // e.g., id<MTLBuffer> or CUdeviceptr
    bool is_owned_ = true;
    std::function<void()> custom_deleter_ = nullptr;
    mutable std::atomic<bool> pending_{false};
    mutable std::mutex completion_mutex_;
    mutable std::vector<std::shared_ptr<Completion>> completions_;
};

} // namespace openkl
