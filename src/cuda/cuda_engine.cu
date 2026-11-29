#ifdef OPENKL_GPU_HIP
#include "../hip/hip_engine.h"
#include "../gpu/hip_runtime_compat.hpp"
#define OPENKL_GPU_NAMESPACE hip
#define OPENKL_GPU_DEVICE DeviceType::HIP
#else
#include "cuda_engine.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#define OPENKL_GPU_NAMESPACE cuda
#define OPENKL_GPU_DEVICE DeviceType::CUDA
#endif
#include "openkl/device/memory_pool.hpp"
#include "openkl/device/stream.hpp"
#include "openkl/device/profiler.hpp"
#include <exception>
#include <map>
#include <mutex>
#include <memory>
#include <atomic>
#include <cstring>
#include <stdexcept>
#include <cmath>
#include <algorithm>
#include <limits>
#include <iostream>
#include <string>

namespace openkl {
namespace OPENKL_GPU_NAMESPACE {

namespace {

constexpr int BLOCK_SIZE = 256;
constexpr int MAX_BLOCKS = 1024;

inline int get_num_blocks(size_t count) {
    if (count == 0) return 1;
    size_t blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (blocks > MAX_BLOCKS) blocks = MAX_BLOCKS;
    return static_cast<int>(blocks);
}

inline void check_cuda(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
}

cudaStream_t active_stream() {
    auto stream = StreamContext::current_stream();
    return stream && stream->device() == OPENKL_GPU_DEVICE
        ? static_cast<cudaStream_t>(stream->native_handle()) : nullptr;
}

class DeviceGuard {
    int previous_;
public:
    explicit DeviceGuard(int device) {
        check_cuda(cudaGetDevice(&previous_), "cudaGetDevice");
        if (device != previous_) check_cuda(cudaSetDevice(device), "cudaSetDevice");
    }
    ~DeviceGuard() { cudaSetDevice(previous_); }
};

MemoryPool& temporary_pool(bool managed) {
    static std::mutex mutex;
    static std::map<std::pair<int, bool>, std::unique_ptr<MemoryPool>> pools;
    int device;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    std::lock_guard<std::mutex> lock(mutex);
    auto& pool = pools[{device, managed}];
    if (!pool) pool = std::make_unique<MemoryPool>([device, managed](size_t bytes) -> void* {
        DeviceGuard guard(device);
        void* pointer = nullptr;
        check_cuda(managed ? cudaMallocManaged(&pointer, bytes) : cudaMalloc(&pointer, bytes), "CUDA temporary allocation");
        return pointer;
    }, [device](void* pointer) {
        int previous = device;
        cudaGetDevice(&previous);
        cudaSetDevice(device);
        cudaFree(pointer);
        cudaSetDevice(previous);
    });
    return *pool;
}

std::atomic<bool> pinned_transfers_enabled{false};
// Includes cached AND live pinned allocations, across every CUDA device.
struct PinnedBudget {
    std::mutex mutex;
    std::map<void*, size_t> sizes;
    size_t allocated = 0;
    static constexpr size_t limit = 32 * 1024 * 1024;
};
MemoryPool& pinned_pool() {
    static auto budget = std::make_shared<PinnedBudget>();
    static MemoryPool pool([state = budget](size_t bytes) -> void* {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (bytes > PinnedBudget::limit - state->allocated) return nullptr;
        void* pointer = nullptr;
        cudaError_t error = cudaHostAlloc(&pointer, bytes, cudaHostAllocPortable);
        if (error == cudaErrorMemoryAllocation) { cudaGetLastError(); return nullptr; }
        check_cuda(error, "cudaHostAlloc");
        try { state->sizes.emplace(pointer, bytes); }
        catch (...) { cudaFreeHost(pointer); throw; }
        state->allocated += bytes;
        return pointer;
    }, [state = budget](void* pointer) {
        std::lock_guard<std::mutex> lock(state->mutex);
        cudaFreeHost(pointer);
        auto entry = state->sizes.find(pointer);
        if (entry != state->sizes.end()) {
            state->allocated -= entry->second;
            state->sizes.erase(entry);
        }
    }, PinnedBudget::limit);
    return pool;
}
std::shared_ptr<void> try_pinned(size_t bytes) {
    // Staging is deliberately limited to transfers large enough to amortize a
    // host copy. These conservative thresholds still need device calibration.
    if (!pinned_transfers_enabled.load() || bytes < 65536 || bytes > 16 * 1024 * 1024) return {};
    try { return pinned_pool().acquire(bytes); }
    catch (const std::bad_alloc&) {
        pinned_pool().trim();
        try { return pinned_pool().acquire(bytes); }
        catch (const std::bad_alloc&) { return {}; }
    }
}

class NativeGpuTrace {
    struct Timer {
        cudaEvent_t begin = nullptr, end = nullptr;
        bool recorded = false;
        Timer() {
            if (cudaEventCreate(&begin) != cudaSuccess) { begin = nullptr; return; }
            if (cudaEventCreate(&end) != cudaSuccess) { cudaEventDestroy(begin); begin = nullptr; end = nullptr; }
        }
        ~Timer() { if (begin) cudaEventDestroy(begin); if (end) cudaEventDestroy(end); }
    };
    ScopedOperationProfile profile_;
    bool enabled_;
    std::vector<std::unique_ptr<Timer>> kernels_;
    Timer* current_kernel_ = nullptr;
    std::vector<std::unique_ptr<Timer>> transfers_;
    NativeGpuTrace* previous_;
    bool uploaded_ = false, downloaded_ = false;
    static NativeGpuTrace*& current() { static thread_local NativeGpuTrace* trace = nullptr; return trace; }
public:
    NativeGpuTrace(const char* name, size_t count, DataType dtype = DataType::Float32)
        : profile_(name, dtype, OPENKL_GPU_DEVICE, count),
          enabled_(DeviceProfiler::instance().is_active()), previous_(current()) {
        current() = this;
        profile_.event.transfer_bytes_known = true;
        if (enabled_) cudaGetDevice(&profile_.event.device_id);
    }
    void begin_kernel(cudaStream_t stream = active_stream()) noexcept {
        if (!enabled_) return;
        try {
            auto timer = std::make_unique<Timer>();
            current_kernel_ = timer.get();
            kernels_.push_back(std::move(timer));
            if (current_kernel_->begin) cudaEventRecord(current_kernel_->begin, stream);
        } catch (...) { current_kernel_ = nullptr; }
    }
    void finish_kernel(cudaStream_t stream = active_stream()) noexcept {
        if (current_kernel_ && current_kernel_->end) current_kernel_->recorded = cudaEventRecord(current_kernel_->end, stream) == cudaSuccess;
    }
    void wait_kernel() {
        auto start = std::chrono::steady_clock::now();
        cudaError_t error = cudaStreamSynchronize(active_stream());
        if (enabled_) profile_.event.synchronization_wait_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count();
        check_cuda(error, "GPU kernel execution");
    }
    void add_wait(uint64_t ns) {
        if (enabled_) profile_.event.synchronization_wait_ns = profile_.event.synchronization_wait_ns.value_or(0) + ns;
    }
    static cudaError_t copy(void* output, const void* input, size_t bytes, cudaMemcpyKind kind, cudaStream_t stream) {
        NativeGpuTrace* trace = current();
        Timer* timer = nullptr;
        if (trace && trace->enabled_) {
            trace->profile_.event.bytes_transferred += bytes;
            trace->uploaded_ |= kind == cudaMemcpyHostToDevice;
            trace->downloaded_ |= kind == cudaMemcpyDeviceToHost;
            try {
                auto item = std::make_unique<Timer>();
                timer = item.get();
                trace->transfers_.push_back(std::move(item));
                if (timer->begin) cudaEventRecord(timer->begin, stream);
            } catch (...) { timer = nullptr; }
        }
        cudaError_t error = cudaMemcpyAsync(output, input, bytes, kind, stream);
        if (timer && timer->end && error == cudaSuccess)
            timer->recorded = cudaEventRecord(timer->end, stream) == cudaSuccess;
        return error;
    }
    ~NativeGpuTrace() noexcept {
        current() = previous_;
        if (!enabled_) return;
        try {
            auto elapsed = [](const std::unique_ptr<Timer>& timer) -> std::optional<uint64_t> {
                if (!timer || !timer->recorded) return {};
                if (cudaEventSynchronize(timer->end) != cudaSuccess) return {};
                float ms = 0;
                if (cudaEventElapsedTime(&ms, timer->begin, timer->end) != cudaSuccess) return {};
                return static_cast<uint64_t>(ms * 1e6);
            };
            uint64_t kernel_ns = 0;
            bool kernels_known = !kernels_.empty();
            for (const auto& timer : kernels_) {
                auto duration = elapsed(timer);
                if (!duration) kernels_known = false; else kernel_ns += *duration;
            }
            if (kernels_known) profile_.event.device_duration_ns = kernel_ns;
            uint64_t transfer_ns = 0;
            bool known = true;
            for (const auto& timer : transfers_) {
                auto duration = elapsed(timer);
                if (!duration) known = false; else transfer_ns += *duration;
            }
            if (known) profile_.event.transfer_duration_ns = transfer_ns;
            profile_.event.timing_source = "host_wall_and_gpu_events";
            profile_.event.transfer_direction = uploaded_ && downloaded_ ? "bidirectional" :
                uploaded_ ? "host_to_device" : downloaded_ ? "device_to_host" : "none";
        } catch (...) {}
    }
};

struct DeviceBufferGuard {
    std::shared_ptr<void> lease, staging;
    cudaStream_t stream = active_stream();
    void* dev_ptr = nullptr;
    bool is_temp = false;
    size_t bytes = 0;
    bool copy_back = false;
    void* host_ptr = nullptr;

    DeviceBufferGuard(const void* ptr, size_t size_bytes, bool read, bool write) {
        bytes = size_bytes;
        host_ptr = const_cast<void*>(ptr);
        copy_back = write;
        if (!ptr || size_bytes == 0) return;

        cudaPointerAttributes attr;
        cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
        bool is_dev = false;
        if (err == cudaSuccess) {
#if defined(OPENKL_GPU_HIP) || (defined(CUDART_VERSION) && CUDART_VERSION >= 10000)
            if (attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged) {
                is_dev = true;
            }
#else
            if (attr.memoryType == cudaMemoryTypeDevice) {
                is_dev = true;
            }
#endif
        } else {
            // Clear error flag from cudaPointerGetAttributes if pointer was not registered
            cudaGetLastError();
        }

        if (is_dev) {
            dev_ptr = const_cast<void*>(ptr);
            is_temp = false;
        } else {
            lease = temporary_pool(false).acquire(size_bytes);
            dev_ptr = lease.get();
            is_temp = true;
            if (read) {
                staging = try_pinned(size_bytes);
                if (staging) {
                    std::memcpy(staging.get(), ptr, size_bytes);
                    // If submission fails, complete any queued transfer before
                    // leases from this partially constructed object unwind.
                    cudaError_t error = NativeGpuTrace::copy(dev_ptr, staging.get(), size_bytes, cudaMemcpyHostToDevice, stream);
                    if (error != cudaSuccess) cudaStreamSynchronize(stream);
                    check_cuda(error, "CUDA asynchronous upload");
                } else {
                    check_cuda(NativeGpuTrace::copy(dev_ptr, ptr, size_bytes, cudaMemcpyHostToDevice, stream), "GPU upload");
                }
            }
        }
    }

    void finish() {
        if (!is_temp || !copy_back || !host_ptr) return;
        auto output_staging = try_pinned(bytes);
        if (output_staging) {
            cudaError_t error = NativeGpuTrace::copy(output_staging.get(), dev_ptr, bytes, cudaMemcpyDeviceToHost, stream);
            cudaError_t completion = cudaStreamSynchronize(stream);
            check_cuda(error, "CUDA asynchronous download");
            check_cuda(completion, "CUDA download completion");
            std::memcpy(host_ptr, output_staging.get(), bytes);
        } else {
            check_cuda(NativeGpuTrace::copy(host_ptr, dev_ptr, bytes, cudaMemcpyDeviceToHost, stream), "GPU download");
            check_cuda(cudaStreamSynchronize(stream), "GPU download completion");
        }
        copy_back = false;
    }
    ~DeviceBufferGuard() {
        // Exceptional unwinding must not recycle an in-flight upload or output.
        if (is_temp) cudaStreamSynchronize(stream);
    }

    void* get() const { return dev_ptr; }
};

// Warp-level shuffle reductions
template <typename T>
__device__ inline T warp_reduce_sum(T val) {
    #pragma unroll
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

template <typename T>
__device__ inline T warp_reduce_min(T val) {
    #pragma unroll
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        T other = __shfl_down_sync(0xffffffff, val, offset);
        if (isnan(other) || other < val) val = other;
    }
    return val;
}

template <typename T>
__device__ inline T warp_reduce_max(T val) {
    #pragma unroll
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        T other = __shfl_down_sync(0xffffffff, val, offset);
        if (isnan(other) || other > val) val = other;
    }
    return val;
}

// Block-level reductions
template <typename T>
__device__ inline T block_reduce_sum(T val) {
    static __shared__ T shared[32];
    int lane = threadIdx.x % warpSize;
    int wid = threadIdx.x / warpSize;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x / warpSize)) ? shared[lane] : T(0);
    if (wid == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

template <typename T>
__device__ inline T block_reduce_min(T val) {
    static __shared__ T shared[32];
    int lane = threadIdx.x % warpSize;
    int wid = threadIdx.x / warpSize;

    val = warp_reduce_min(val);
    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x / warpSize)) ? shared[lane] : static_cast<T>(CUDART_INF_F);
    if (wid == 0) {
        val = warp_reduce_min(val);
    }
    return val;
}

template <typename T>
__device__ inline T block_reduce_max(T val) {
    static __shared__ T shared[32];
    int lane = threadIdx.x % warpSize;
    int wid = threadIdx.x / warpSize;

    val = warp_reduce_max(val);
    if (lane == 0) {
        shared[wid] = val;
    }
    __syncthreads();

    val = (threadIdx.x < (blockDim.x / warpSize)) ? shared[lane] : -static_cast<T>(CUDART_INF_F);
    if (wid == 0) {
        val = warp_reduce_max(val);
    }
    return val;
}

// ==============================================================================
// Kernel Definitions
// ==============================================================================

// Reductions
template <typename InT, typename AccT>
__global__ void k_sum(const InT* __restrict__ in, AccT* __restrict__ block_sums, size_t n) {
    AccT acc = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        acc += static_cast<AccT>(in[i]);
    }
    acc = block_reduce_sum<AccT>(acc);
    if (threadIdx.x == 0) {
        block_sums[blockIdx.x] = acc;
    }
}

__global__ void k_min_float(const float* __restrict__ in, float* __restrict__ block_mins, size_t n) {
    float acc = CUDART_INF_F;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        if (isnan(in[i]) || in[i] < acc) acc = in[i];
    }
    acc = block_reduce_min<float>(acc);
    if (threadIdx.x == 0) {
        block_mins[blockIdx.x] = acc;
    }
}

__global__ void k_max_float(const float* __restrict__ in, float* __restrict__ block_maxs, size_t n) {
    float acc = -CUDART_INF_F;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        if (isnan(in[i]) || in[i] > acc) acc = in[i];
    }
    acc = block_reduce_max<float>(acc);
    if (threadIdx.x == 0) {
        block_maxs[blockIdx.x] = acc;
    }
}

// Binary arithmetic
__global__ void k_add_float(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = a[i] + b[i];
    }
}

__global__ void k_subtract_float(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = a[i] - b[i];
    }
}

__global__ void k_multiply_float(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = a[i] * b[i];
    }
}

__global__ void k_divide_float(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = a[i] / b[i];
    }
}

__global__ void k_modulo_float(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        float y = b[i];
        out[i] = (y == 0.0f) ? CUDART_NAN_F : (a[i] - floorf(a[i] / y) * y);
    }
}

__global__ void k_power_float(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = powf(a[i], b[i]);
    }
}

// Scalar arithmetic
__global__ void k_add_scalar_float(const float* __restrict__ a, float scalar, float* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = a[i] + scalar;
    }
}

__global__ void k_subtract_scalar_float(const float* __restrict__ a, float scalar, float* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = a[i] - scalar;
    }
}

__global__ void k_rsubtract_scalar_float(const float* __restrict__ a, float scalar, float* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = scalar - a[i];
    }
}

__global__ void k_multiply_scalar_float(const float* __restrict__ a, float scalar, float* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = a[i] * scalar;
    }
}

__global__ void k_divide_scalar_float(const float* __restrict__ a, float scalar, float* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = a[i] / scalar;
    }
}

__global__ void k_rdivide_scalar_float(const float* __restrict__ a, float scalar, float* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = scalar / a[i];
    }
}

__global__ void k_modulo_scalar_float(const float* __restrict__ a, float scalar, float* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = (scalar == 0.0f) ? CUDART_NAN_F : (a[i] - floorf(a[i] / scalar) * scalar);
    }
}

__global__ void k_power_scalar_float(const float* __restrict__ a, float scalar, float* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = powf(a[i], scalar);
    }
}

__global__ void k_rpower_scalar_float(const float* __restrict__ a, float scalar, float* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = powf(scalar, a[i]);
    }
}

// Unary math
__global__ void k_abs_float(const float* __restrict__ a, float* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = fabsf(a[i]);
    }
}

__global__ void k_sqrt_float(const float* __restrict__ a, float* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = sqrtf(a[i]);
    }
}

__global__ void k_exp_float(const float* __restrict__ a, float* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = expf(a[i]);
    }
}

__global__ void k_log_float(const float* __restrict__ a, float* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = logf(a[i]);
    }
}

// Comparisons
__global__ void k_greater_than_float(const float* __restrict__ a, float threshold, uint8_t* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = (a[i] > threshold) ? 1 : 0;
    }
}

__global__ void k_greater_equal_float(const float* __restrict__ a, float threshold, uint8_t* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = (a[i] >= threshold) ? 1 : 0;
    }
}

__global__ void k_less_than_float(const float* __restrict__ a, float threshold, uint8_t* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = (a[i] < threshold) ? 1 : 0;
    }
}

__global__ void k_less_equal_float(const float* __restrict__ a, float threshold, uint8_t* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = (a[i] <= threshold) ? 1 : 0;
    }
}

__global__ void k_equal_float(const float* __restrict__ a, float threshold, uint8_t* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = (a[i] == threshold) ? 1 : 0;
    }
}

__global__ void k_not_equal_float(const float* __restrict__ a, float threshold, uint8_t* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = (a[i] != threshold) ? 1 : 0;
    }
}

__global__ void k_greater_than_binary_float(const float* __restrict__ a, const float* __restrict__ b, uint8_t* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = (a[i] > b[i]) ? 1 : 0;
    }
}

__global__ void k_greater_equal_binary_float(const float* __restrict__ a, const float* __restrict__ b, uint8_t* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = (a[i] >= b[i]) ? 1 : 0;
    }
}

__global__ void k_less_than_binary_float(const float* __restrict__ a, const float* __restrict__ b, uint8_t* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = (a[i] < b[i]) ? 1 : 0;
    }
}

__global__ void k_less_equal_binary_float(const float* __restrict__ a, const float* __restrict__ b, uint8_t* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = (a[i] <= b[i]) ? 1 : 0;
    }
}

__global__ void k_equal_binary_float(const float* __restrict__ a, const float* __restrict__ b, uint8_t* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = (a[i] == b[i]) ? 1 : 0;
    }
}

__global__ void k_not_equal_binary_float(const float* __restrict__ a, const float* __restrict__ b, uint8_t* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = (a[i] != b[i]) ? 1 : 0;
    }
}

// Bitwise & Boolean
__global__ void k_bitwise_and_u8(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, uint8_t* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = a[i] & b[i];
    }
}

__global__ void k_bitwise_or_u8(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, uint8_t* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = a[i] | b[i];
    }
}

__global__ void k_bitwise_xor_u8(const uint8_t* __restrict__ a, const uint8_t* __restrict__ b, uint8_t* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = a[i] ^ b[i];
    }
}

__global__ void k_bitwise_not_u8(const uint8_t* __restrict__ a, uint8_t* __restrict__ out, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        out[i] = (a[i] == 0) ? 1 : 0;
    }
}

struct WideInteger { uint64_t low, high; };
__host__ __device__ inline WideInteger add_wide(WideInteger a, WideInteger b) {
    uint64_t low = a.low + b.low;
    return {low, a.high + b.high + (low < a.low)};
}
__device__ inline WideInteger warp_sum_wide(WideInteger value) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        WideInteger other{__shfl_down_sync(0xffffffff, value.low, offset),
                          __shfl_down_sync(0xffffffff, value.high, offset)};
        value = add_wide(value, other);
    }
    return value;
}
template<class T> __global__ void k_sum_integer_wide(const T* input, WideInteger* output, size_t n) {
    WideInteger value{0, 0};
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(blockDim.x) * gridDim.x) {
        int64_t item = input[i];
        value = add_wide(value, {static_cast<uint64_t>(item), item < 0 ? UINT64_MAX : uint64_t(0)});
    }
    value = warp_sum_wide(value);
    __shared__ WideInteger partials[32];
    int lane = threadIdx.x % warpSize, group = threadIdx.x / warpSize;
    if (!lane) partials[group] = value;
    __syncthreads();
    if (!group) {
        value = lane < blockDim.x / warpSize ? partials[lane] : WideInteger{0, 0};
        value = warp_sum_wide(value);
        if (!lane) output[blockIdx.x] = value;
    }
}
inline double wide_to_double(WideInteger value) {
#if defined(__SIZEOF_INT128__)
    __uint128_t bits = (static_cast<__uint128_t>(value.high) << 64) | value.low;
    if (value.high >> 63) return -static_cast<double>(~bits + 1);
    return static_cast<double>(bits);
#else
    bool negative = value.high >> 63;
    if (negative) {
        value.low = ~value.low + 1;
        value.high = ~value.high + (value.low == 0);
    }
    double result = std::ldexp(static_cast<double>(value.high), 64) + static_cast<double>(value.low);
    return negative ? -result : result;
#endif
}

__global__ void k_matmul_float(const float* a, const float* b, float* out, size_t M, size_t K, size_t N) {
    __shared__ float left[16][16], right[16][16];
    size_t row = size_t(blockIdx.y) * 16 + threadIdx.y;
    size_t col = size_t(blockIdx.x) * 16 + threadIdx.x;
    float sum = 0;
    for (size_t tile = 0; tile < (K + 15) / 16; ++tile) {
        size_t x = tile * 16 + threadIdx.x, y = tile * 16 + threadIdx.y;
        left[threadIdx.y][threadIdx.x] = row < M && x < K ? a[row * K + x] : 0;
        right[threadIdx.y][threadIdx.x] = y < K && col < N ? b[y * N + col] : 0;
        __syncthreads();
        for (int i = 0; i < 16; ++i) sum += left[threadIdx.y][i] * right[i][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) out[row * N + col] = sum;
}

bool ordinary_host_pointer(const void* pointer) {
    cudaPointerAttributes attributes{};
    cudaError_t error = cudaPointerGetAttributes(&attributes, pointer);
    if (error != cudaSuccess) { (void)cudaGetLastError(); return true; }
    // Recent runtimes can report unregistered host memory successfully, rather
    // than returning an invalid-pointer error. Device/managed storage must not
    // be fed to a CPU staging memcpy.
#ifdef OPENKL_GPU_HIP
    return attributes.type == hipMemoryTypeHost || (!attributes.devicePointer && !attributes.isManaged);
#else
    return attributes.type == cudaMemoryTypeHost || attributes.type == cudaMemoryTypeUnregistered;
#endif
}
bool try_chunked_add(const void* a, const void* b, void* output, size_t count, NativeGpuTrace& profile) {
    constexpr size_t chunk_bytes = 1024 * 1024, chunk_elements = chunk_bytes / sizeof(float);
    if (!pinned_transfers_enabled.load() || count < 2 * chunk_elements) return false;
    if (count > SIZE_MAX / sizeof(float)) throw std::overflow_error("Transfer byte count overflow");
    size_t bytes = count * sizeof(float);
    auto overlaps = [bytes](const void* x, const void* y) {
        auto left = reinterpret_cast<uintptr_t>(x), right = reinterpret_cast<uintptr_t>(y);
        return left >= right ? left - right < bytes : right - left < bytes;
    };
    if (!a || !b || !output || overlaps(a, output) || overlaps(b, output) ||
        !ordinary_host_pointer(a) || !ordinary_host_pointer(b) || !ordinary_host_pointer(output)) return false;
    struct Slot {
        std::shared_ptr<void> host_a, host_b, host_out, gpu_a, gpu_b, gpu_out;
        cudaStream_t stream = nullptr;
        bool pending = false;
        size_t offset = 0, elements = 0;
        bool initialize() {
            host_a = try_pinned(chunk_bytes); host_b = try_pinned(chunk_bytes); host_out = try_pinned(chunk_bytes);
            if (!host_a || !host_b || !host_out) return false;
            gpu_a = temporary_pool(false).acquire(chunk_bytes);
            gpu_b = temporary_pool(false).acquire(chunk_bytes);
            gpu_out = temporary_pool(false).acquire(chunk_bytes);
            check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "GPU pipeline stream");
            return true;
        }
        ~Slot() {
            if (stream) { (void)cudaStreamSynchronize(stream); (void)cudaStreamDestroy(stream); }
        }
        void finish(void* output, NativeGpuTrace& profile) {
            if (!pending) return;
            auto start = std::chrono::steady_clock::now();
            check_cuda(cudaStreamSynchronize(stream), "GPU pipeline completion");
            profile.add_wait(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start).count());
            std::memcpy(static_cast<float*>(output) + offset, host_out.get(), elements * sizeof(float));
            pending = false;
        }
    } slots[2];
    if (!slots[0].initialize() || !slots[1].initialize()) return false;
    struct Anchor {
        cudaEvent_t event = nullptr;
        ~Anchor() { if (event) (void)cudaEventDestroy(event); }
    } anchor;
    flush_batch();
    check_cuda(cudaEventCreate(&anchor.event), "GPU pipeline ordering event");
    check_cuda(cudaEventRecord(anchor.event, active_stream()), "GPU pipeline ordering record");
    check_cuda(cudaStreamWaitEvent(slots[0].stream, anchor.event, 0), "GPU pipeline ordering wait");
    check_cuda(cudaStreamWaitEvent(slots[1].stream, anchor.event, 0), "GPU pipeline ordering wait");
    size_t iteration = 0;
    for (size_t offset = 0; offset < count; offset += chunk_elements, ++iteration) {
        auto& slot = slots[iteration % 2];
        slot.finish(output, profile);
        slot.offset = offset; slot.elements = std::min(chunk_elements, count - offset);
        size_t transfer_bytes = slot.elements * sizeof(float);
        std::memcpy(slot.host_a.get(), static_cast<const float*>(a) + offset, transfer_bytes);
        std::memcpy(slot.host_b.get(), static_cast<const float*>(b) + offset, transfer_bytes);
        check_cuda(NativeGpuTrace::copy(slot.gpu_a.get(), slot.host_a.get(), transfer_bytes, cudaMemcpyHostToDevice, slot.stream), "GPU pipeline upload A");
        check_cuda(NativeGpuTrace::copy(slot.gpu_b.get(), slot.host_b.get(), transfer_bytes, cudaMemcpyHostToDevice, slot.stream), "GPU pipeline upload B");
        profile.begin_kernel(slot.stream);
        k_add_float<<<get_num_blocks(slot.elements), BLOCK_SIZE, 0, slot.stream>>>(
            static_cast<const float*>(slot.gpu_a.get()), static_cast<const float*>(slot.gpu_b.get()),
            static_cast<float*>(slot.gpu_out.get()), slot.elements);
        profile.finish_kernel(slot.stream);
        check_cuda(NativeGpuTrace::copy(slot.host_out.get(), slot.gpu_out.get(), transfer_bytes, cudaMemcpyDeviceToHost, slot.stream), "GPU pipeline download");
        slot.pending = true;
    }
    slots[0].finish(output, profile); slots[1].finish(output, profile);
    return true;
}

// Shared CUDA/HIP command graph: only owned contiguous Float32 buffers enter
// this path. Kernel argument values are copied by the graph API.
class GraphCompletion : public Completion, public std::enable_shared_from_this<GraphCompletion> {
    mutable std::mutex mutex_;
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t executable_ = nullptr;
    cudaGraphNode_t last_ = nullptr;
    cudaEvent_t start_ = nullptr, done_ = nullptr;
    cudaStream_t stream_;
    int device_ = 0;
    bool submitted_ = false, completed_ = false;
    std::exception_ptr error_;
    std::vector<std::shared_ptr<Buffer>> keepers_;
    std::vector<std::shared_ptr<Completion>> dependencies_;
    size_t operations_ = 0;
    uint64_t session_ = 0;
    std::chrono::steady_clock::time_point host_start_ = std::chrono::steady_clock::now();
public:
    explicit GraphCompletion(cudaStream_t stream) : stream_(stream) {
        check_cuda(cudaGetDevice(&device_), "GPU graph device");
        try {
            check_cuda(cudaGraphCreate(&graph_, 0), "GPU graph creation");
            check_cuda(cudaEventCreate(&start_), "GPU start event");
            check_cuda(cudaEventCreate(&done_), "GPU completion event");
        } catch (...) {
            if (done_) cudaEventDestroy(done_);
            if (start_) cudaEventDestroy(start_);
            if (graph_) cudaGraphDestroy(graph_);
            throw;
        }
        if (DeviceProfiler::instance().is_active()) session_ = DeviceProfiler::instance().session_id();
    }
    ~GraphCompletion() {
        try { wait(); } catch (...) {}
        try {
            DeviceGuard guard(device_);
            if (executable_) cudaGraphExecDestroy(executable_);
            if (graph_) cudaGraphDestroy(graph_);
            if (start_) cudaEventDestroy(start_);
            if (done_) cudaEventDestroy(done_);
        } catch (...) {}
    }
    bool submitted() const { std::lock_guard<std::mutex> lock(mutex_); return submitted_; }
    void submit() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (error_) std::rethrow_exception(error_);
        if (submitted_) return;
        try {
            DeviceGuard guard(device_);
            check_cuda(cudaGraphInstantiateWithFlags(&executable_, graph_, 0), "GPU graph instantiation");
            check_cuda(cudaEventRecord(start_, stream_), "GPU graph start");
            check_cuda(cudaGraphLaunch(executable_, stream_), "GPU graph launch");
            check_cuda(cudaEventRecord(done_, stream_), "GPU graph completion");
            submitted_ = true;
        } catch (...) {
            // A launch can succeed before recording its completion event fails.
            // Drain that work before exposing a terminal failure or releasing
            // owners. Never retry instantiation over a partially built graph.
            auto failure = std::current_exception();
            try { DeviceGuard guard(device_); (void)cudaStreamSynchronize(stream_); } catch (...) {}
            error_ = failure;
            submitted_ = true;
            std::rethrow_exception(failure);
        }
    }
    bool ready() const override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (completed_ || error_) return true;
        if (!submitted_) return false;
        DeviceGuard guard(device_);
        return cudaEventQuery(done_) != cudaErrorNotReady;
    }
    void wait() override {
        { std::lock_guard<std::mutex> lock(mutex_); if (completed_) { if (error_) std::rethrow_exception(error_); return; } }
        std::exception_ptr error;
        try {
            submit();
            DeviceGuard guard(device_);
            check_cuda(cudaEventSynchronize(done_), "GPU graph wait");
            for (auto& dependency : dependencies_) dependency->wait();
        } catch (...) {
            error = std::current_exception();
            try { DeviceGuard guard(device_); cudaStreamSynchronize(stream_); } catch (...) {}
        }
        std::vector<std::shared_ptr<Buffer>> released;
        bool record = false;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!completed_) {
                if (error) error_ = error;
                completed_ = true;
                released.swap(keepers_);
                record = session_ != 0;
            }
            error = error_;
        }
        // Mark completion before releasing owners: their Buffer destructors can
        // recursively observe this same fence without waiting again.
        released.clear();
        if (record) {
            try {
                ProfileEvent event{};
                event.op_name = "gpu_graph";
                event.dtype = DataType::Float32;
                event.device = OPENKL_GPU_DEVICE;
                event.requested_device = OPENKL_GPU_DEVICE;
                event.device_id = device_;
                event.operation_count = operations_;
                event.transfer_bytes_known = true;
                event.dispatch_reason = "native command graph";
                event.duration_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - host_start_).count();
                event.timing_source = "host_wall_and_gpu_events";
                float elapsed = 0;
                DeviceGuard guard(device_);
                if (!error && cudaEventElapsedTime(&elapsed, start_, done_) == cudaSuccess)
                    event.device_duration_ns = static_cast<uint64_t>(elapsed * 1e6);
                if (error) event.fallback_reason = "graph execution failed";
                DeviceProfiler::instance().record_completed(std::move(event), session_);
            } catch (...) {}
        }
        if (error) std::rethrow_exception(error);
    }
    void depend_on(const std::shared_ptr<Completion>& dependency) {
        if (dependency.get() == this) return;
        // Host wait is a conservative fallback for arbitrary completion types.
        // Graph producers on the same runtime use GPU-side event waits.
        auto producer = std::dynamic_pointer_cast<GraphCompletion>(dependency);
        if (!producer) { dependency->wait(); return; }
        producer->submit();
        DeviceGuard guard(device_);
        std::lock_guard<std::mutex> lock(mutex_);
        if (submitted_) throw std::runtime_error("GPU graph submitted during encoding");
        dependencies_.push_back(dependency);
        cudaGraphNode_t node;
        check_cuda(cudaGraphAddEventWaitNode(&node, graph_, last_ ? &last_ : nullptr,
            last_ ? 1 : 0, producer->done_), "GPU graph dependency");
        last_ = node;
    }
    bool encode(const char* operation, const std::shared_ptr<Buffer>& a,
                const std::shared_ptr<Buffer>& b, const std::shared_ptr<Buffer>& out, size_t count) {
        void* function = nullptr;
        std::string name(operation);
        if (name == "add") function = reinterpret_cast<void*>(k_add_float);
        else if (name == "subtract") function = reinterpret_cast<void*>(k_subtract_float);
        else if (name == "multiply") function = reinterpret_cast<void*>(k_multiply_float);
        else if (name == "divide") function = reinterpret_cast<void*>(k_divide_float);
        else return false;
        if (count > a->size() / sizeof(float) || count > b->size() / sizeof(float) || count > out->size() / sizeof(float))
            throw std::invalid_argument("GPU graph kernel exceeds its buffer bounds");
        DeviceGuard guard(device_);
        std::lock_guard<std::mutex> lock(mutex_);
        if (submitted_) return false;
        keepers_.push_back(a); keepers_.push_back(b); keepers_.push_back(out);
        a->add_completion(shared_from_this());
        b->add_completion(shared_from_this());
        out->add_completion(shared_from_this());
        const float* input_a = static_cast<const float*>(a->device_data());
        const float* input_b = static_cast<const float*>(b->device_data());
        float* output = static_cast<float*>(out->device_data());
        void* arguments[] = {&input_a, &input_b, &output, &count};
        cudaKernelNodeParams parameters{};
        parameters.func = function;
        parameters.gridDim = dim3(get_num_blocks(count));
        parameters.blockDim = dim3(BLOCK_SIZE);
        parameters.kernelParams = arguments;
        cudaGraphNode_t node;
        check_cuda(cudaGraphAddKernelNode(&node, graph_, last_ ? &last_ : nullptr,
            last_ ? 1 : 0, &parameters), "GPU graph kernel");
        last_ = node;
        ++operations_;
        return true;
    }
};
struct GraphContext {
    cudaStream_t stream;
    std::function<void(std::shared_ptr<Completion>)> track;
    std::shared_ptr<GraphCompletion> current;
};
thread_local std::unique_ptr<GraphContext> graph_context;

} // anonymous namespace

// ==============================================================================
// Host Interface Implementation
// ==============================================================================

bool is_available() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    return (err == cudaSuccess && count > 0);
}

std::string get_device_name() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return "None";
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        return std::string(prop.name);
    }
    return "Unknown NVIDIA GPU";
}

void* allocate_managed(size_t bytes) {
    if (bytes == 0 || !is_available()) return nullptr;
    void* ptr = nullptr;
    cudaError_t err = cudaMallocManaged(&ptr, bytes);
    if (err != cudaSuccess) {
        return nullptr;
    }
    return ptr;
}

MemoryPoolStats temporary_pool_stats(bool managed) { return temporary_pool(managed).stats(); }
void set_temporary_pool_limit(size_t bytes, bool managed) { temporary_pool(managed).set_limit(bytes); }
size_t free_memory_bytes() {
    size_t available = 0, total = 0;
    check_cuda(cudaMemGetInfo(&available, &total), "GPU memory availability");
    return available;
}
std::string runtime_info() {
    int runtime = 0, driver = 0;
    check_cuda(cudaRuntimeGetVersion(&runtime), "GPU runtime version");
    check_cuda(cudaDriverGetVersion(&driver), "GPU driver version");
    return get_device_name() + "|runtime=" + std::to_string(runtime) + "|driver=" + std::to_string(driver);
}

void set_pinned_transfers_enabled(bool enabled) { pinned_transfers_enabled.store(enabled); }
MemoryPoolStats pinned_transfer_pool_stats() { return pinned_pool().stats(); }
void trim_temporary_pools() { temporary_pool(false).trim(); temporary_pool(true).trim(); pinned_pool().trim(); }

static std::mutex stream_devices_mutex;
static std::map<void*, int> stream_devices;
void* create_stream() {
    int device;
    check_cuda(cudaGetDevice(&device), "cudaGetDevice");
    cudaStream_t stream;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreate");
    try {
        std::lock_guard<std::mutex> lock(stream_devices_mutex);
        stream_devices.emplace(stream, device);
    } catch (...) { cudaStreamDestroy(stream); throw; }
    return stream;
}
void activate_stream_device(void* handle) {
    int device;
    {
        std::lock_guard<std::mutex> lock(stream_devices_mutex);
        auto entry = stream_devices.find(handle);
        if (entry == stream_devices.end()) throw std::runtime_error("Unknown CUDA stream");
        device = entry->second;
    }
    check_cuda(cudaSetDevice(device), "CUDA stream device selection");
}
void free_stream(void* handle) {
    int previous = 0;
    cudaGetDevice(&previous);
    {
        std::lock_guard<std::mutex> lock(stream_devices_mutex);
        auto entry = stream_devices.find(handle);
        if (entry != stream_devices.end()) {
            cudaSetDevice(entry->second);
            stream_devices.erase(entry);
        }
    }
    cudaStreamDestroy(static_cast<cudaStream_t>(handle));
    cudaSetDevice(previous);
}

void begin_batch(void* handle, std::function<void(std::shared_ptr<Completion>)> track) {
    if (!handle || graph_context) throw std::runtime_error("GPU batch requires a native stream and cannot be nested");
    activate_stream_device(handle);
    graph_context = std::make_unique<GraphContext>();
    graph_context->stream = static_cast<cudaStream_t>(handle);
    graph_context->track = std::move(track);
}
void flush_batch() { if (graph_context && graph_context->current) graph_context->current->submit(); }
void end_batch() {
    if (!graph_context) throw std::runtime_error("No GPU graph batch is active");
    auto context = std::move(graph_context);
    if (context->current) context->current->submit();
}
bool enqueue_binary(const char* operation, const std::shared_ptr<Buffer>& a,
                    const std::shared_ptr<Buffer>& b, const std::shared_ptr<Buffer>& out, size_t count) {
    if (!graph_context || !count || !a || !b || !out || a->device() != OPENKL_GPU_DEVICE ||
        b->device() != OPENKL_GPU_DEVICE || out->device() != OPENKL_GPU_DEVICE) return false;
    if (!graph_context->current || graph_context->current->submitted()) {
        graph_context->current = std::make_shared<GraphCompletion>(graph_context->stream);
        graph_context->track(graph_context->current);
    }
    auto current = graph_context->current;
    for (auto& buffer : {a, b, out})
        for (auto& dependency : buffer->dependencies())
            if (dependency != current) current->depend_on(dependency);
    return current->encode(operation, a, b, out, count);
}

void free_managed(void* ptr) {
    if (ptr) {
        cudaFree(ptr);
    }
}

// Reductions
double sum_float(const void* data, size_t count) {
    if (count == 0 || !is_available()) return 0.0;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    auto scratch = temporary_pool(true).acquire(blocks * sizeof(double));
    auto* partial = static_cast<double*>(scratch.get());

    DeviceBufferGuard guard(data, count * sizeof(float), true, false);
    profile.begin_kernel();
    k_sum<float, double><<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(guard.get()), partial, count
    );
    profile.finish_kernel();
    profile.wait_kernel();

    double total = 0.0;
    for (int i = 0; i < blocks; ++i) {
        total += partial[i];
    }
    return total;
}

double sum_double(const void* data, size_t count) {
    if (count == 0 || !is_available()) return 0.0;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float64);
    auto scratch = temporary_pool(true).acquire(blocks * sizeof(double));
    auto* partial = static_cast<double*>(scratch.get());

    DeviceBufferGuard guard(data, count * sizeof(double), true, false);
    profile.begin_kernel();
    k_sum<double, double><<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const double*>(guard.get()), partial, count
    );
    profile.finish_kernel();
    profile.wait_kernel();

    double total = 0.0;
    for (int i = 0; i < blocks; ++i) {
        total += partial[i];
    }
    return total;
}

double sum_int32(const void* data, size_t count) {
    if (!count || !is_available()) return 0;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Int32);
    auto scratch = temporary_pool(true).acquire(blocks * sizeof(WideInteger));
    auto* partial = static_cast<WideInteger*>(scratch.get());
    DeviceBufferGuard guard(data, count * sizeof(int32_t), true, false);
    profile.begin_kernel();
    k_sum_integer_wide<int32_t><<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const int32_t*>(guard.get()), partial, count);
    profile.finish_kernel();
    profile.wait_kernel();
    WideInteger total{0, 0};
    for (int i = 0; i < blocks; ++i) total = add_wide(total, partial[i]);
    return wide_to_double(total);
}

double sum_int64(const void* data, size_t count) {
    if (!count || !is_available()) return 0;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Int64);
    auto scratch = temporary_pool(true).acquire(blocks * sizeof(WideInteger));
    auto* partial = static_cast<WideInteger*>(scratch.get());
    DeviceBufferGuard guard(data, count * sizeof(int64_t), true, false);
    profile.begin_kernel();
    k_sum_integer_wide<int64_t><<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const int64_t*>(guard.get()), partial, count);
    profile.finish_kernel();
    profile.wait_kernel();
    WideInteger total{0, 0};
    for (int i = 0; i < blocks; ++i) total = add_wide(total, partial[i]);
    return wide_to_double(total);
}

double min_float(const void* data, size_t count) {
    if (count == 0 || !is_available()) return std::numeric_limits<double>::quiet_NaN();
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    auto scratch = temporary_pool(true).acquire(blocks * sizeof(float));
    auto* partial = static_cast<float*>(scratch.get());

    DeviceBufferGuard guard(data, count * sizeof(float), true, false);
    profile.begin_kernel();
    k_min_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(guard.get()), partial, count
    );
    profile.finish_kernel();
    profile.wait_kernel();

    float m = partial[0];
    for (int i = 1; i < blocks; ++i) {
        if (std::isnan(partial[i]) || partial[i] < m) m = partial[i];
    }
    return static_cast<double>(m);
}

double max_float(const void* data, size_t count) {
    if (count == 0 || !is_available()) return std::numeric_limits<double>::quiet_NaN();
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    auto scratch = temporary_pool(true).acquire(blocks * sizeof(float));
    auto* partial = static_cast<float*>(scratch.get());

    DeviceBufferGuard guard(data, count * sizeof(float), true, false);
    profile.begin_kernel();
    k_max_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(guard.get()), partial, count
    );
    profile.finish_kernel();
    profile.wait_kernel();

    float m = partial[0];
    for (int i = 1; i < blocks; ++i) {
        if (std::isnan(partial[i]) || partial[i] > m) m = partial[i];
    }
    return static_cast<double>(m);
}

void matmul_float(const void* a, const void* b, void* out, size_t M, size_t K, size_t N) {
    if (!M || !N || !is_available()) return;
    auto bytes = [](size_t rows, size_t columns) {
        if (columns && rows > SIZE_MAX / columns / sizeof(float)) throw std::overflow_error("GEMM byte count overflow");
        return rows * columns * sizeof(float);
    };
    if (M > size_t(65535) * 16 || N > size_t(INT32_MAX) * 16 || K > SIZE_MAX - 15)
        throw std::invalid_argument("GEMM dimensions exceed the native launch limits");
    NativeGpuTrace profile(__func__, M * N);
    DeviceBufferGuard ga(a, bytes(M, K), true, false), gb(b, bytes(K, N), true, false);
    DeviceBufferGuard go(out, bytes(M, N), false, true);
    profile.begin_kernel();
    k_matmul_float<<<dim3((N + 15) / 16, (M + 15) / 16), dim3(16, 16), 0, active_stream()>>>(
        static_cast<const float*>(ga.get()), static_cast<const float*>(gb.get()),
        static_cast<float*>(go.get()), M, K, N);
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

// Binary arithmetic
void add_float(const void* a, const void* b, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    if (try_chunked_add(a, b, out, count, profile)) return;
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    profile.begin_kernel();
    k_add_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<float*>(go.get()),
        count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void subtract_float(const void* a, const void* b, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    profile.begin_kernel();
    k_subtract_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<float*>(go.get()),
        count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void multiply_float(const void* a, const void* b, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    profile.begin_kernel();
    k_multiply_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<float*>(go.get()),
        count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void divide_float(const void* a, const void* b, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    profile.begin_kernel();
    k_divide_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<float*>(go.get()),
        count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void modulo_float(const void* a, const void* b, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    profile.begin_kernel();
    k_modulo_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<float*>(go.get()),
        count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void power_float(const void* a, const void* b, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    profile.begin_kernel();
    k_power_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<float*>(go.get()),
        count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

// Scalar arithmetic
void add_scalar_float(const void* a, float scalar, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    profile.begin_kernel();
    k_add_scalar_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()), scalar,
        static_cast<float*>(go.get()), count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void subtract_scalar_float(const void* a, float scalar, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    profile.begin_kernel();
    k_subtract_scalar_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()), scalar,
        static_cast<float*>(go.get()), count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void rsubtract_scalar_float(const void* a, float scalar, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    profile.begin_kernel();
    k_rsubtract_scalar_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()), scalar,
        static_cast<float*>(go.get()), count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void multiply_scalar_float(const void* a, float scalar, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    profile.begin_kernel();
    k_multiply_scalar_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()), scalar,
        static_cast<float*>(go.get()), count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void divide_scalar_float(const void* a, float scalar, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    profile.begin_kernel();
    k_divide_scalar_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()), scalar,
        static_cast<float*>(go.get()), count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void rdivide_scalar_float(const void* a, float scalar, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    profile.begin_kernel();
    k_rdivide_scalar_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()), scalar,
        static_cast<float*>(go.get()), count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void modulo_scalar_float(const void* a, float scalar, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    profile.begin_kernel();
    k_modulo_scalar_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()), scalar,
        static_cast<float*>(go.get()), count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void power_scalar_float(const void* a, float scalar, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    profile.begin_kernel();
    k_power_scalar_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()), scalar,
        static_cast<float*>(go.get()), count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void rpower_scalar_float(const void* a, float scalar, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    profile.begin_kernel();
    k_rpower_scalar_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()), scalar,
        static_cast<float*>(go.get()), count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

// Unary math
void abs_float(const void* a, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    profile.begin_kernel();
    k_abs_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()),
        static_cast<float*>(go.get()),
        count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void sqrt_float(const void* a, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    profile.begin_kernel();
    k_sqrt_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()),
        static_cast<float*>(go.get()),
        count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void exp_float(const void* a, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    profile.begin_kernel();
    k_exp_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()),
        static_cast<float*>(go.get()),
        count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void log_float(const void* a, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    profile.begin_kernel();
    k_log_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()),
        static_cast<float*>(go.get()),
        count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

// Comparisons
void greater_than_float(const void* a, float threshold, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    profile.begin_kernel();
    k_greater_than_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()), threshold,
        static_cast<uint8_t*>(go.get()), count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void greater_equal_float(const void* a, float threshold, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    profile.begin_kernel();
    k_greater_equal_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()), threshold,
        static_cast<uint8_t*>(go.get()), count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void less_than_float(const void* a, float threshold, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    profile.begin_kernel();
    k_less_than_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()), threshold,
        static_cast<uint8_t*>(go.get()), count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void less_equal_float(const void* a, float threshold, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    profile.begin_kernel();
    k_less_equal_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()), threshold,
        static_cast<uint8_t*>(go.get()), count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void equal_float(const void* a, float threshold, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    profile.begin_kernel();
    k_equal_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()), threshold,
        static_cast<uint8_t*>(go.get()), count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void not_equal_float(const void* a, float threshold, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    profile.begin_kernel();
    k_not_equal_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()), threshold,
        static_cast<uint8_t*>(go.get()), count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void greater_than_binary_float(const void* a, const void* b, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    profile.begin_kernel();
    k_greater_than_binary_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<uint8_t*>(go.get()),
        count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void greater_equal_binary_float(const void* a, const void* b, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    profile.begin_kernel();
    k_greater_equal_binary_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<uint8_t*>(go.get()),
        count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void less_than_binary_float(const void* a, const void* b, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    profile.begin_kernel();
    k_less_than_binary_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<uint8_t*>(go.get()),
        count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void less_equal_binary_float(const void* a, const void* b, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    profile.begin_kernel();
    k_less_equal_binary_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<uint8_t*>(go.get()),
        count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void equal_binary_float(const void* a, const void* b, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    profile.begin_kernel();
    k_equal_binary_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<uint8_t*>(go.get()),
        count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void not_equal_binary_float(const void* a, const void* b, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::Float32);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    profile.begin_kernel();
    k_not_equal_binary_float<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<uint8_t*>(go.get()),
        count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

// Boolean & Bitwise
void bitwise_and_u8(const void* a, const void* b, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::UInt8);
    DeviceBufferGuard ga(a, count * sizeof(uint8_t), true, false);
    DeviceBufferGuard gb(b, count * sizeof(uint8_t), true, false);
    DeviceBufferGuard go(out, count * sizeof(uint8_t), false, true);

    profile.begin_kernel();
    k_bitwise_and_u8<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const uint8_t*>(ga.get()),
        static_cast<const uint8_t*>(gb.get()),
        static_cast<uint8_t*>(go.get()),
        count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void bitwise_or_u8(const void* a, const void* b, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::UInt8);
    DeviceBufferGuard ga(a, count * sizeof(uint8_t), true, false);
    DeviceBufferGuard gb(b, count * sizeof(uint8_t), true, false);
    DeviceBufferGuard go(out, count * sizeof(uint8_t), false, true);

    profile.begin_kernel();
    k_bitwise_or_u8<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const uint8_t*>(ga.get()),
        static_cast<const uint8_t*>(gb.get()),
        static_cast<uint8_t*>(go.get()),
        count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void bitwise_xor_u8(const void* a, const void* b, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::UInt8);
    DeviceBufferGuard ga(a, count * sizeof(uint8_t), true, false);
    DeviceBufferGuard gb(b, count * sizeof(uint8_t), true, false);
    DeviceBufferGuard go(out, count * sizeof(uint8_t), false, true);

    profile.begin_kernel();
    k_bitwise_xor_u8<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const uint8_t*>(ga.get()),
        static_cast<const uint8_t*>(gb.get()),
        static_cast<uint8_t*>(go.get()),
        count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

void bitwise_not_u8(const void* a, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    NativeGpuTrace profile(__func__, count, DataType::UInt8);
    DeviceBufferGuard ga(a, count * sizeof(uint8_t), true, false);
    DeviceBufferGuard go(out, count * sizeof(uint8_t), false, true);

    profile.begin_kernel();
    k_bitwise_not_u8<<<blocks, BLOCK_SIZE, 0, active_stream()>>>(
        static_cast<const uint8_t*>(ga.get()),
        static_cast<uint8_t*>(go.get()),
        count
    );
    profile.finish_kernel();
    profile.wait_kernel();
    go.finish();
}

} // namespace cuda
} // namespace openkl
