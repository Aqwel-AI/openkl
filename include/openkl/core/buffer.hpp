#pragma once

#include "openkl/core/types.hpp"
#include <cstddef>
#include <memory>

#include <functional>

namespace openkl {

class Buffer {
public:
    Buffer(size_t size_in_bytes, DeviceType device = DeviceType::CPU);
    ~Buffer();

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;

    void* data() noexcept { return data_; }
    const void* data() const noexcept { return data_; }

    template<typename T>
    T* as() noexcept {
        return reinterpret_cast<T*>(data_);
    }

    template<typename T>
    const T* as() const noexcept {
        return reinterpret_cast<const T*>(data_);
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
};

} // namespace openkl
