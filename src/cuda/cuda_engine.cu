#include "cuda_engine.h"
#include <cuda_runtime.h>
#include <cmath>
#include <algorithm>
#include <limits>
#include <iostream>
#include <string>

namespace openkl {
namespace cuda {

namespace {

constexpr int BLOCK_SIZE = 256;
constexpr int MAX_BLOCKS = 1024;

inline int get_num_blocks(size_t count) {
    if (count == 0) return 1;
    size_t blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    if (blocks > MAX_BLOCKS) blocks = MAX_BLOCKS;
    return static_cast<int>(blocks);
}

struct DeviceBufferGuard {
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
#if defined(CUDART_VERSION) && CUDART_VERSION >= 10000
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
            cudaMalloc(&dev_ptr, size_bytes);
            is_temp = true;
            if (read) {
                cudaMemcpy(dev_ptr, ptr, size_bytes, cudaMemcpyHostToDevice);
            }
        }
    }

    ~DeviceBufferGuard() {
        if (is_temp && dev_ptr) {
            if (copy_back && host_ptr) {
                cudaMemcpy(host_ptr, dev_ptr, bytes, cudaMemcpyDeviceToHost);
            }
            cudaFree(dev_ptr);
        }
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
        if (other < val) val = other;
    }
    return val;
}

template <typename T>
__device__ inline T warp_reduce_max(T val) {
    #pragma unroll
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        T other = __shfl_down_sync(0xffffffff, val, offset);
        if (other > val) val = other;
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

    val = (threadIdx.x < (blockDim.x / warpSize)) ? shared[lane] : std::numeric_limits<T>::infinity();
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

    val = (threadIdx.x < (blockDim.x / warpSize)) ? shared[lane] : -std::numeric_limits<T>::infinity();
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
    float acc = std::numeric_limits<float>::infinity();
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        if (in[i] < acc) acc = in[i];
    }
    acc = block_reduce_min<float>(acc);
    if (threadIdx.x == 0) {
        block_mins[blockIdx.x] = acc;
    }
}

__global__ void k_max_float(const float* __restrict__ in, float* __restrict__ block_maxs, size_t n) {
    float acc = -std::numeric_limits<float>::infinity();
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        if (in[i] > acc) acc = in[i];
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

void free_managed(void* ptr) {
    if (ptr) {
        cudaFree(ptr);
    }
}

// Reductions
double sum_float(const void* data, size_t count) {
    if (count == 0 || !is_available()) return 0.0;
    int blocks = get_num_blocks(count);
    double* partial = nullptr;
    cudaMallocManaged(&partial, blocks * sizeof(double));

    DeviceBufferGuard guard(data, count * sizeof(float), true, false);
    k_sum<float, double><<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(guard.get()), partial, count
    );
    cudaDeviceSynchronize();

    double total = 0.0;
    for (int i = 0; i < blocks; ++i) {
        total += partial[i];
    }
    cudaFree(partial);
    return total;
}

double sum_double(const void* data, size_t count) {
    if (count == 0 || !is_available()) return 0.0;
    int blocks = get_num_blocks(count);
    double* partial = nullptr;
    cudaMallocManaged(&partial, blocks * sizeof(double));

    DeviceBufferGuard guard(data, count * sizeof(double), true, false);
    k_sum<double, double><<<blocks, BLOCK_SIZE>>>(
        static_cast<const double*>(guard.get()), partial, count
    );
    cudaDeviceSynchronize();

    double total = 0.0;
    for (int i = 0; i < blocks; ++i) {
        total += partial[i];
    }
    cudaFree(partial);
    return total;
}

double sum_int32(const void* data, size_t count) {
    if (count == 0 || !is_available()) return 0.0;
    int blocks = get_num_blocks(count);
    double* partial = nullptr;
    cudaMallocManaged(&partial, blocks * sizeof(double));

    DeviceBufferGuard guard(data, count * sizeof(int32_t), true, false);
    k_sum<int32_t, double><<<blocks, BLOCK_SIZE>>>(
        static_cast<const int32_t*>(guard.get()), partial, count
    );
    cudaDeviceSynchronize();

    double total = 0.0;
    for (int i = 0; i < blocks; ++i) {
        total += partial[i];
    }
    cudaFree(partial);
    return total;
}

double sum_int64(const void* data, size_t count) {
    if (count == 0 || !is_available()) return 0.0;
    int blocks = get_num_blocks(count);
    double* partial = nullptr;
    cudaMallocManaged(&partial, blocks * sizeof(double));

    DeviceBufferGuard guard(data, count * sizeof(int64_t), true, false);
    k_sum<int64_t, double><<<blocks, BLOCK_SIZE>>>(
        static_cast<const int64_t*>(guard.get()), partial, count
    );
    cudaDeviceSynchronize();

    double total = 0.0;
    for (int i = 0; i < blocks; ++i) {
        total += partial[i];
    }
    cudaFree(partial);
    return total;
}

double min_float(const void* data, size_t count) {
    if (count == 0 || !is_available()) return std::numeric_limits<double>::quiet_NaN();
    int blocks = get_num_blocks(count);
    float* partial = nullptr;
    cudaMallocManaged(&partial, blocks * sizeof(float));

    DeviceBufferGuard guard(data, count * sizeof(float), true, false);
    k_min_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(guard.get()), partial, count
    );
    cudaDeviceSynchronize();

    float m = partial[0];
    for (int i = 1; i < blocks; ++i) {
        if (partial[i] < m) m = partial[i];
    }
    cudaFree(partial);
    return static_cast<double>(m);
}

double max_float(const void* data, size_t count) {
    if (count == 0 || !is_available()) return std::numeric_limits<double>::quiet_NaN();
    int blocks = get_num_blocks(count);
    float* partial = nullptr;
    cudaMallocManaged(&partial, blocks * sizeof(float));

    DeviceBufferGuard guard(data, count * sizeof(float), true, false);
    k_max_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(guard.get()), partial, count
    );
    cudaDeviceSynchronize();

    float m = partial[0];
    for (int i = 1; i < blocks; ++i) {
        if (partial[i] > m) m = partial[i];
    }
    cudaFree(partial);
    return static_cast<double>(m);
}

// Binary arithmetic
void add_float(const void* a, const void* b, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    k_add_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<float*>(go.get()),
        count
    );
    cudaDeviceSynchronize();
}

void subtract_float(const void* a, const void* b, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    k_subtract_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<float*>(go.get()),
        count
    );
    cudaDeviceSynchronize();
}

void multiply_float(const void* a, const void* b, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    k_multiply_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<float*>(go.get()),
        count
    );
    cudaDeviceSynchronize();
}

void divide_float(const void* a, const void* b, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    k_divide_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<float*>(go.get()),
        count
    );
    cudaDeviceSynchronize();
}

void modulo_float(const void* a, const void* b, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    k_modulo_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<float*>(go.get()),
        count
    );
    cudaDeviceSynchronize();
}

void power_float(const void* a, const void* b, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    k_power_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<float*>(go.get()),
        count
    );
    cudaDeviceSynchronize();
}

// Scalar arithmetic
void add_scalar_float(const void* a, float scalar, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    k_add_scalar_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()), scalar,
        static_cast<float*>(go.get()), count
    );
    cudaDeviceSynchronize();
}

void subtract_scalar_float(const void* a, float scalar, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    k_subtract_scalar_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()), scalar,
        static_cast<float*>(go.get()), count
    );
    cudaDeviceSynchronize();
}

void rsubtract_scalar_float(const void* a, float scalar, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    k_rsubtract_scalar_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()), scalar,
        static_cast<float*>(go.get()), count
    );
    cudaDeviceSynchronize();
}

void multiply_scalar_float(const void* a, float scalar, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    k_multiply_scalar_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()), scalar,
        static_cast<float*>(go.get()), count
    );
    cudaDeviceSynchronize();
}

void divide_scalar_float(const void* a, float scalar, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    k_divide_scalar_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()), scalar,
        static_cast<float*>(go.get()), count
    );
    cudaDeviceSynchronize();
}

void rdivide_scalar_float(const void* a, float scalar, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    k_rdivide_scalar_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()), scalar,
        static_cast<float*>(go.get()), count
    );
    cudaDeviceSynchronize();
}

void modulo_scalar_float(const void* a, float scalar, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    k_modulo_scalar_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()), scalar,
        static_cast<float*>(go.get()), count
    );
    cudaDeviceSynchronize();
}

void power_scalar_float(const void* a, float scalar, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    k_power_scalar_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()), scalar,
        static_cast<float*>(go.get()), count
    );
    cudaDeviceSynchronize();
}

void rpower_scalar_float(const void* a, float scalar, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    k_rpower_scalar_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()), scalar,
        static_cast<float*>(go.get()), count
    );
    cudaDeviceSynchronize();
}

// Unary math
void abs_float(const void* a, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    k_abs_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()),
        static_cast<float*>(go.get()),
        count
    );
    cudaDeviceSynchronize();
}

void sqrt_float(const void* a, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    k_sqrt_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()),
        static_cast<float*>(go.get()),
        count
    );
    cudaDeviceSynchronize();
}

void exp_float(const void* a, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    k_exp_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()),
        static_cast<float*>(go.get()),
        count
    );
    cudaDeviceSynchronize();
}

void log_float(const void* a, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out, count * sizeof(float), false, true);

    k_log_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()),
        static_cast<float*>(go.get()),
        count
    );
    cudaDeviceSynchronize();
}

// Comparisons
void greater_than_float(const void* a, float threshold, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    k_greater_than_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()), threshold,
        static_cast<uint8_t*>(go.get()), count
    );
    cudaDeviceSynchronize();
}

void greater_equal_float(const void* a, float threshold, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    k_greater_equal_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()), threshold,
        static_cast<uint8_t*>(go.get()), count
    );
    cudaDeviceSynchronize();
}

void less_than_float(const void* a, float threshold, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    k_less_than_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()), threshold,
        static_cast<uint8_t*>(go.get()), count
    );
    cudaDeviceSynchronize();
}

void less_equal_float(const void* a, float threshold, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    k_less_equal_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()), threshold,
        static_cast<uint8_t*>(go.get()), count
    );
    cudaDeviceSynchronize();
}

void equal_float(const void* a, float threshold, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    k_equal_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()), threshold,
        static_cast<uint8_t*>(go.get()), count
    );
    cudaDeviceSynchronize();
}

void not_equal_float(const void* a, float threshold, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    k_not_equal_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()), threshold,
        static_cast<uint8_t*>(go.get()), count
    );
    cudaDeviceSynchronize();
}

void greater_than_binary_float(const void* a, const void* b, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    k_greater_than_binary_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<uint8_t*>(go.get()),
        count
    );
    cudaDeviceSynchronize();
}

void greater_equal_binary_float(const void* a, const void* b, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    k_greater_equal_binary_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<uint8_t*>(go.get()),
        count
    );
    cudaDeviceSynchronize();
}

void less_than_binary_float(const void* a, const void* b, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    k_less_than_binary_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<uint8_t*>(go.get()),
        count
    );
    cudaDeviceSynchronize();
}

void less_equal_binary_float(const void* a, const void* b, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    k_less_equal_binary_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<uint8_t*>(go.get()),
        count
    );
    cudaDeviceSynchronize();
}

void equal_binary_float(const void* a, const void* b, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    k_equal_binary_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<uint8_t*>(go.get()),
        count
    );
    cudaDeviceSynchronize();
}

void not_equal_binary_float(const void* a, const void* b, void* out_mask, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(float), true, false);
    DeviceBufferGuard gb(b, count * sizeof(float), true, false);
    DeviceBufferGuard go(out_mask, count * sizeof(uint8_t), false, true);

    k_not_equal_binary_float<<<blocks, BLOCK_SIZE>>>(
        static_cast<const float*>(ga.get()),
        static_cast<const float*>(gb.get()),
        static_cast<uint8_t*>(go.get()),
        count
    );
    cudaDeviceSynchronize();
}

// Boolean & Bitwise
void bitwise_and_u8(const void* a, const void* b, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(uint8_t), true, false);
    DeviceBufferGuard gb(b, count * sizeof(uint8_t), true, false);
    DeviceBufferGuard go(out, count * sizeof(uint8_t), false, true);

    k_bitwise_and_u8<<<blocks, BLOCK_SIZE>>>(
        static_cast<const uint8_t*>(ga.get()),
        static_cast<const uint8_t*>(gb.get()),
        static_cast<uint8_t*>(go.get()),
        count
    );
    cudaDeviceSynchronize();
}

void bitwise_or_u8(const void* a, const void* b, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(uint8_t), true, false);
    DeviceBufferGuard gb(b, count * sizeof(uint8_t), true, false);
    DeviceBufferGuard go(out, count * sizeof(uint8_t), false, true);

    k_bitwise_or_u8<<<blocks, BLOCK_SIZE>>>(
        static_cast<const uint8_t*>(ga.get()),
        static_cast<const uint8_t*>(gb.get()),
        static_cast<uint8_t*>(go.get()),
        count
    );
    cudaDeviceSynchronize();
}

void bitwise_xor_u8(const void* a, const void* b, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(uint8_t), true, false);
    DeviceBufferGuard gb(b, count * sizeof(uint8_t), true, false);
    DeviceBufferGuard go(out, count * sizeof(uint8_t), false, true);

    k_bitwise_xor_u8<<<blocks, BLOCK_SIZE>>>(
        static_cast<const uint8_t*>(ga.get()),
        static_cast<const uint8_t*>(gb.get()),
        static_cast<uint8_t*>(go.get()),
        count
    );
    cudaDeviceSynchronize();
}

void bitwise_not_u8(const void* a, void* out, size_t count) {
    if (count == 0 || !is_available()) return;
    int blocks = get_num_blocks(count);
    DeviceBufferGuard ga(a, count * sizeof(uint8_t), true, false);
    DeviceBufferGuard go(out, count * sizeof(uint8_t), false, true);

    k_bitwise_not_u8<<<blocks, BLOCK_SIZE>>>(
        static_cast<const uint8_t*>(ga.get()),
        static_cast<uint8_t*>(go.get()),
        count
    );
    cudaDeviceSynchronize();
}

} // namespace cuda
} // namespace openkl
