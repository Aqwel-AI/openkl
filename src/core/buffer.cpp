#include "openkl/core/allocation_budget.hpp"
#include "openkl/core/buffer.hpp"
#include "openkl/device/context.hpp"
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <exception>

#ifdef OPENKL_ENABLE_METAL
#include "../metal/metal_engine.h"
#endif

#ifdef OPENKL_ENABLE_CUDA
#include "../cuda/cuda_engine.h"
#endif
#ifdef OPENKL_ENABLE_HIP
#include "../hip/hip_engine.h"
#endif

namespace openkl {

Buffer::Buffer(size_t size_in_bytes, DeviceType device)
    : size_(size_in_bytes), device_(device) {
    if (size_ && AllocationBudget::active()) {
        if (size_ > SIZE_MAX - 63) throw std::bad_alloc();
        const auto bytes = (size_ + 63) & ~size_t(63);
        // Capture before allocation so constructor failures unwind the charge.
        custom_deleter_ = [charge = std::make_shared<AllocationBudget::Reservation>(bytes)] {
            (void)charge;
        };
    }
    allocate();
}

Buffer::~Buffer() {
    deallocate();
}

Buffer::Buffer(Buffer&& other) noexcept
    : data_(other.data_),
      size_(other.size_),
      device_(other.device_),
      native_handle_(other.native_handle_),
      is_owned_(other.is_owned_),
      custom_deleter_(std::move(other.custom_deleter_)),
      pending_(other.pending_.exchange(false)),
      completions_(std::move(other.completions_)) {
    other.data_ = nullptr;
    other.size_ = 0;
    other.native_handle_ = nullptr;
    other.is_owned_ = true;
}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this != &other) {
        deallocate();
        data_ = other.data_;
        size_ = other.size_;
        device_ = other.device_;
        native_handle_ = other.native_handle_;
        is_owned_ = other.is_owned_;
        custom_deleter_ = std::move(other.custom_deleter_);
        completions_ = std::move(other.completions_);
        pending_.store(other.pending_.exchange(false));
        other.data_ = nullptr;
        other.size_ = 0;
        other.native_handle_ = nullptr;
        other.is_owned_ = true;
    }
    return *this;
}

void Buffer::add_completion(std::shared_ptr<Completion> completion) {
    if (!completion) return;
    std::lock_guard<std::mutex> lock(completion_mutex_);
    if (std::find(completions_.begin(), completions_.end(), completion) == completions_.end())
        completions_.push_back(std::move(completion));
    pending_.store(true, std::memory_order_release);
}
void Buffer::synchronize(const std::shared_ptr<Completion>& except) const {
    std::vector<std::shared_ptr<Completion>> waiting;
    {
        std::lock_guard<std::mutex> lock(completion_mutex_);
        for (auto& completion : completions_) if (completion != except) waiting.push_back(completion);
    }
    std::exception_ptr error;
    for (auto& completion : waiting) {
        try { completion->wait(); } catch (...) { if (!error) error = std::current_exception(); }
    }
    if (error) std::rethrow_exception(error);
    {
        std::lock_guard<std::mutex> lock(completion_mutex_);
        completions_.erase(std::remove_if(completions_.begin(), completions_.end(), [&](const auto& item) {
            return std::find(waiting.begin(), waiting.end(), item) != waiting.end();
        }), completions_.end());
        pending_.store(!completions_.empty(), std::memory_order_release);
    }
}

void Buffer::allocate() {
    const auto requested_device = device_;
    if (size_ == 0) {
        data_ = nullptr;
        native_handle_ = nullptr;
        return;
    }

    if (size_ > SIZE_MAX - 63) throw std::bad_alloc();
    size_t alloc_bytes = (size_ + 63) & ~size_t(63); // round up to multiple of 64

#ifdef OPENKL_ENABLE_METAL
    if (device_ == DeviceType::Metal && metal::is_available()) {
        data_ = metal::allocate_buffer(alloc_bytes, &native_handle_);
        if (data_) {
            return;
        }
        // Fallback to CPU if allocation failed
        device_ = DeviceType::CPU;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (device_ == DeviceType::CUDA && cuda::is_available()) {
        data_ = cuda::allocate_managed(alloc_bytes);
        if (data_) {
            native_handle_ = data_;
            return;
        }
        // Fallback to CPU if allocation failed
        device_ = DeviceType::CPU;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (device_ == DeviceType::HIP && hip::is_available()) {
        data_ = hip::allocate_managed(alloc_bytes);
        if (data_) {
            native_handle_ = data_;
            return;
        }
        // Fallback to CPU if allocation failed
        device_ = DeviceType::CPU;
    }
#endif

    if (requested_device != DeviceType::CPU && requested_device != DeviceType::Auto)
        DeviceContextManager::require_execution_device(DeviceType::CPU, "device allocation");
    device_ = DeviceType::CPU; // Report the actual allocation after an unavailable-backend fallback.
    // Standard 64-byte aligned CPU allocation
#if defined(_MSC_VER)
    data_ = _aligned_malloc(alloc_bytes, 64);
    if (!data_) {
        throw std::bad_alloc();
    }
#else
    void* ptr = nullptr;
    int ret = posix_memalign(&ptr, 64, alloc_bytes);
    if (ret != 0 || !ptr) {
        throw std::bad_alloc();
    }
    data_ = ptr;
#endif
    device_ = DeviceType::CPU;
    native_handle_ = nullptr;
}

void Buffer::deallocate() {
    // Metal command buffers retain their native MTLBuffers. Other allocations
    // need their pending users drained before releasing the underlying pointer.
    if (pending_.load() && device_ != DeviceType::Metal) {
        try { synchronize(); } catch (...) { /* Failures surface at explicit read/sync boundaries. */ }
    }
    completions_.clear();
    pending_.store(false);
    // Keep any reservation alive through the backend free, including early returns.
    auto release = std::move(custom_deleter_);
    if (release) release();

    if (!is_owned_) {
        data_ = nullptr;
        native_handle_ = nullptr;
        return;
    }

    if (!data_ && !native_handle_) {
        return;
    }

#ifdef OPENKL_ENABLE_METAL
    if (native_handle_ && device_ == DeviceType::Metal) {
        metal::free_buffer(native_handle_);
        native_handle_ = nullptr;
        data_ = nullptr;
        return;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (device_ == DeviceType::CUDA && data_) {
        cuda::free_managed(data_);
        data_ = nullptr;
        native_handle_ = nullptr;
        return;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (device_ == DeviceType::HIP && data_) {
        hip::free_managed(data_);
        data_ = nullptr;
        native_handle_ = nullptr;
        return;
    }
#endif

    if (data_) {
#if defined(_MSC_VER)
        _aligned_free(data_);
#else
        std::free(data_);
#endif
        data_ = nullptr;
    }
}

std::shared_ptr<Buffer> Buffer::create(size_t size_in_bytes, DeviceType device) {
    return std::make_shared<Buffer>(size_in_bytes, device);
}

std::shared_ptr<Buffer> Buffer::from_data(const void* src, size_t size_in_bytes, DeviceType device) {
    auto buf = std::make_shared<Buffer>(size_in_bytes, device);
    if (src && size_in_bytes > 0 && buf->data()) {
        std::memcpy(buf->data(), src, size_in_bytes);
    }
    return buf;
}

std::shared_ptr<Buffer> Buffer::from_unowned(void* ptr, size_t size_in_bytes, DeviceType device, std::function<void()> deleter) {
    auto buf = std::shared_ptr<Buffer>(new Buffer(0, device));
    buf->data_ = ptr;
    buf->size_ = size_in_bytes;
    buf->is_owned_ = false;
    buf->custom_deleter_ = std::move(deleter);
    return buf;
}

} // namespace openkl
