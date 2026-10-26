#import "metal_engine.h"
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#if defined(OPENKL_ENABLE_MPS)
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#endif
#include <mutex>
#include <unordered_map>
#include <vector>
#include <iostream>
#include <limits>
#include <cmath>
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>

namespace openkl {
namespace metal {

static const char* METAL_SOURCE = R"MSL(
#include <metal_stdlib>
using namespace metal;

// 1. Reductions
kernel void sum_float(device const float* in [[buffer(0)]],
                      device float* out [[buffer(1)]],
                      constant uint& n [[buffer(2)]],
                      threadgroup float* shared_data [[threadgroup(0)]],
                      uint tid [[thread_position_in_threadgroup]],
                      uint bid [[threadgroup_position_in_grid]],
                      uint threads_per_group [[threads_per_threadgroup]],
                      uint gid [[thread_position_in_grid]]) {
    float acc = (gid < n) ? in[gid] : 0.0f;
    shared_data[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = threads_per_group / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_data[tid] += shared_data[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        out[bid] = shared_data[0];
    }
}

kernel void sum_int32(device const int* in [[buffer(0)]],
                      device int* out [[buffer(1)]],
                      constant uint& n [[buffer(2)]],
                      threadgroup int* shared_data [[threadgroup(0)]],
                      uint tid [[thread_position_in_threadgroup]],
                      uint bid [[threadgroup_position_in_grid]],
                      uint threads_per_group [[threads_per_threadgroup]],
                      uint gid [[thread_position_in_grid]]) {
    int acc = (gid < n) ? in[gid] : 0;
    shared_data[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = threads_per_group / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_data[tid] += shared_data[tid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        out[bid] = shared_data[0];
    }
}

kernel void min_float(device const float* in [[buffer(0)]],
                      device float* out [[buffer(1)]],
                      constant uint& n [[buffer(2)]],
                      threadgroup float* shared_data [[threadgroup(0)]],
                      uint tid [[thread_position_in_threadgroup]],
                      uint bid [[threadgroup_position_in_grid]],
                      uint threads_per_group [[threads_per_threadgroup]],
                      uint gid [[thread_position_in_grid]]) {
    float acc = (gid < n) ? in[gid] : INFINITY;
    shared_data[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = threads_per_group / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_data[tid] = min(shared_data[tid], shared_data[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        out[bid] = shared_data[0];
    }
}

kernel void max_float(device const float* in [[buffer(0)]],
                      device float* out [[buffer(1)]],
                      constant uint& n [[buffer(2)]],
                      threadgroup float* shared_data [[threadgroup(0)]],
                      uint tid [[thread_position_in_threadgroup]],
                      uint bid [[threadgroup_position_in_grid]],
                      uint threads_per_group [[threads_per_threadgroup]],
                      uint gid [[thread_position_in_grid]]) {
    float acc = (gid < n) ? in[gid] : -INFINITY;
    shared_data[tid] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = threads_per_group / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_data[tid] = max(shared_data[tid], shared_data[tid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0) {
        out[bid] = shared_data[0];
    }
}

// 2. Arithmetic
kernel void add_float(device const float* a [[buffer(0)]],
                      device const float* b [[buffer(1)]],
                      device float* out [[buffer(2)]],
                      constant uint& n [[buffer(3)]],
                      uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = a[id] + b[id];
}

kernel void add_scalar_float(device const float* a [[buffer(0)]],
                             constant float& s [[buffer(1)]],
                             device float* out [[buffer(2)]],
                             constant uint& n [[buffer(3)]],
                             uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = a[id] + s;
}

kernel void subtract_float(device const float* a [[buffer(0)]],
                           device const float* b [[buffer(1)]],
                           device float* out [[buffer(2)]],
                           constant uint& n [[buffer(3)]],
                           uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = a[id] - b[id];
}

kernel void subtract_scalar_float(device const float* a [[buffer(0)]],
                                  constant float& s [[buffer(1)]],
                                  device float* out [[buffer(2)]],
                                  constant uint& n [[buffer(3)]],
                                  uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = a[id] - s;
}

kernel void rsubtract_scalar_float(device const float* a [[buffer(0)]],
                                   constant float& s [[buffer(1)]],
                                   device float* out [[buffer(2)]],
                                   constant uint& n [[buffer(3)]],
                                   uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = s - a[id];
}

kernel void multiply_float(device const float* a [[buffer(0)]],
                           device const float* b [[buffer(1)]],
                           device float* out [[buffer(2)]],
                           constant uint& n [[buffer(3)]],
                           uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = a[id] * b[id];
}

kernel void multiply_scalar_float(device const float* a [[buffer(0)]],
                                  constant float& s [[buffer(1)]],
                                  device float* out [[buffer(2)]],
                                  constant uint& n [[buffer(3)]],
                                  uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = a[id] * s;
}

kernel void divide_float(device const float* a [[buffer(0)]],
                         device const float* b [[buffer(1)]],
                         device float* out [[buffer(2)]],
                         constant uint& n [[buffer(3)]],
                         uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = a[id] / b[id];
}

kernel void divide_scalar_float(device const float* a [[buffer(0)]],
                                constant float& s [[buffer(1)]],
                                device float* out [[buffer(2)]],
                                constant uint& n [[buffer(3)]],
                                uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = a[id] / s;
}

kernel void rdivide_scalar_float(device const float* a [[buffer(0)]],
                                 constant float& s [[buffer(1)]],
                                 device float* out [[buffer(2)]],
                                 constant uint& n [[buffer(3)]],
                                 uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = s / a[id];
}

kernel void modulo_float(device const float* a [[buffer(0)]],
                         device const float* b [[buffer(1)]],
                         device float* out [[buffer(2)]],
                         constant uint& n [[buffer(3)]],
                         uint id [[thread_position_in_grid]]) {
    if (id < n) {
        float y = b[id];
        out[id] = (y == 0.0f) ? NAN : (a[id] - floor(a[id] / y) * y);
    }
}

kernel void modulo_scalar_float(device const float* a [[buffer(0)]],
                                constant float& s [[buffer(1)]],
                                device float* out [[buffer(2)]],
                                constant uint& n [[buffer(3)]],
                                uint id [[thread_position_in_grid]]) {
    if (id < n) {
        out[id] = (s == 0.0f) ? NAN : (a[id] - floor(a[id] / s) * s);
    }
}

kernel void power_float(device const float* a [[buffer(0)]],
                        device const float* b [[buffer(1)]],
                        device float* out [[buffer(2)]],
                        constant uint& n [[buffer(3)]],
                        uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = pow(a[id], b[id]);
}

kernel void power_scalar_float(device const float* a [[buffer(0)]],
                               constant float& s [[buffer(1)]],
                               device float* out [[buffer(2)]],
                               constant uint& n [[buffer(3)]],
                               uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = pow(a[id], s);
}

kernel void rpower_scalar_float(device const float* a [[buffer(0)]],
                                constant float& s [[buffer(1)]],
                                device float* out [[buffer(2)]],
                                constant uint& n [[buffer(3)]],
                                uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = pow(s, a[id]);
}

// 3. Unary Math
kernel void abs_float(device const float* a [[buffer(0)]],
                      device float* out [[buffer(1)]],
                      constant uint& n [[buffer(2)]],
                      uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = abs(a[id]);
}

kernel void sqrt_float(device const float* a [[buffer(0)]],
                       device float* out [[buffer(1)]],
                       constant uint& n [[buffer(2)]],
                       uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = sqrt(a[id]);
}

kernel void exp_float(device const float* a [[buffer(0)]],
                      device float* out [[buffer(1)]],
                      constant uint& n [[buffer(2)]],
                      uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = exp(a[id]);
}

kernel void log_float(device const float* a [[buffer(0)]],
                      device float* out [[buffer(1)]],
                      constant uint& n [[buffer(2)]],
                      uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = log(a[id]);
}

// 4. Comparisons
kernel void greater_than_float(device const float* a [[buffer(0)]],
                               constant float& threshold [[buffer(1)]],
                               device uchar* out [[buffer(2)]],
                               constant uint& n [[buffer(3)]],
                               uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = (a[id] > threshold) ? 1 : 0;
}

kernel void greater_equal_float(device const float* a [[buffer(0)]],
                                constant float& threshold [[buffer(1)]],
                                device uchar* out [[buffer(2)]],
                                constant uint& n [[buffer(3)]],
                                uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = (a[id] >= threshold) ? 1 : 0;
}

kernel void less_than_float(device const float* a [[buffer(0)]],
                            constant float& threshold [[buffer(1)]],
                            device uchar* out [[buffer(2)]],
                            constant uint& n [[buffer(3)]],
                            uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = (a[id] < threshold) ? 1 : 0;
}

kernel void less_equal_float(device const float* a [[buffer(0)]],
                             constant float& threshold [[buffer(1)]],
                             device uchar* out [[buffer(2)]],
                             constant uint& n [[buffer(3)]],
                             uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = (a[id] <= threshold) ? 1 : 0;
}

kernel void equal_float(device const float* a [[buffer(0)]],
                        constant float& threshold [[buffer(1)]],
                        device uchar* out [[buffer(2)]],
                        constant uint& n [[buffer(3)]],
                        uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = (a[id] == threshold) ? 1 : 0;
}

kernel void not_equal_float(device const float* a [[buffer(0)]],
                            constant float& threshold [[buffer(1)]],
                            device uchar* out [[buffer(2)]],
                            constant uint& n [[buffer(3)]],
                            uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = (a[id] != threshold) ? 1 : 0;
}

kernel void greater_than_binary_float(device const float* a [[buffer(0)]],
                                      device const float* b [[buffer(1)]],
                                      device uchar* out [[buffer(2)]],
                                      constant uint& n [[buffer(3)]],
                                      uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = (a[id] > b[id]) ? 1 : 0;
}

kernel void greater_equal_binary_float(device const float* a [[buffer(0)]],
                                       device const float* b [[buffer(1)]],
                                       device uchar* out [[buffer(2)]],
                                       constant uint& n [[buffer(3)]],
                                       uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = (a[id] >= b[id]) ? 1 : 0;
}

kernel void less_than_binary_float(device const float* a [[buffer(0)]],
                                   device const float* b [[buffer(1)]],
                                   device uchar* out [[buffer(2)]],
                                   constant uint& n [[buffer(3)]],
                                   uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = (a[id] < b[id]) ? 1 : 0;
}

kernel void less_equal_binary_float(device const float* a [[buffer(0)]],
                                    device const float* b [[buffer(1)]],
                                    device uchar* out [[buffer(2)]],
                                    constant uint& n [[buffer(3)]],
                                    uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = (a[id] <= b[id]) ? 1 : 0;
}

kernel void equal_binary_float(device const float* a [[buffer(0)]],
                               device const float* b [[buffer(1)]],
                               device uchar* out [[buffer(2)]],
                               constant uint& n [[buffer(3)]],
                               uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = (a[id] == b[id]) ? 1 : 0;
}

kernel void not_equal_binary_float(device const float* a [[buffer(0)]],
                                   device const float* b [[buffer(1)]],
                                   device uchar* out [[buffer(2)]],
                                   constant uint& n [[buffer(3)]],
                                   uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = (a[id] != b[id]) ? 1 : 0;
}

// 5. Bitwise & Boolean
kernel void bitwise_and_u8(device const uchar* a [[buffer(0)]],
                           device const uchar* b [[buffer(1)]],
                           device uchar* out [[buffer(2)]],
                           constant uint& n [[buffer(3)]],
                           uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = a[id] & b[id];
}

kernel void bitwise_or_u8(device const uchar* a [[buffer(0)]],
                          device const uchar* b [[buffer(1)]],
                          device uchar* out [[buffer(2)]],
                          constant uint& n [[buffer(3)]],
                          uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = a[id] | b[id];
}

kernel void bitwise_xor_u8(device const uchar* a [[buffer(0)]],
                           device const uchar* b [[buffer(1)]],
                           device uchar* out [[buffer(2)]],
                           constant uint& n [[buffer(3)]],
                           uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = a[id] ^ b[id];
}

kernel void bitwise_not_u8(device const uchar* a [[buffer(0)]],
                           device uchar* out [[buffer(1)]],
                           constant uint& n [[buffer(2)]],
                           uint id [[thread_position_in_grid]]) {
    if (id < n) out[id] = (a[id] == 0) ? 1 : 0;
}

// 6. Vector Kernels (AI / LLM Embeddings)
kernel void vector_cosine_similarity(device const float* vectors [[buffer(0)]],
                                     constant const float* query [[buffer(1)]],
                                     constant float& query_norm [[buffer(2)]],
                                     constant uint& dim [[buffer(3)]],
                                     constant uint& num_vectors [[buffer(4)]],
                                     device float* out_scores [[buffer(5)]],
                                     uint gid [[thread_position_in_grid]]) {
    if (gid >= num_vectors) return;
    device const float* vec = vectors + (gid * dim);
    float dot = 0.0f;
    float norm_sq = 0.0f;
    uint j = 0;
    for (; j + 3 < dim; j += 4) {
        float4 v = *reinterpret_cast<device const float4*>(vec + j);
        float4 q = *reinterpret_cast<constant const float4*>(query + j);
        dot += v.x * q.x + v.y * q.y + v.z * q.z + v.w * q.w;
        norm_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    for (; j < dim; ++j) {
        float v = vec[j];
        float q = query[j];
        dot += v * q;
        norm_sq += v * v;
    }
    float vec_norm = sqrt(norm_sq);
    float denom = query_norm * vec_norm;
    out_scores[gid] = (denom > 1e-12f) ? (dot / denom) : 0.0f;
}

kernel void vector_dot_product(device const float* vectors [[buffer(0)]],
                               constant const float* query [[buffer(1)]],
                               constant uint& dim [[buffer(2)]],
                               constant uint& num_vectors [[buffer(3)]],
                               device float* out_scores [[buffer(4)]],
                               uint gid [[thread_position_in_grid]]) {
    if (gid >= num_vectors) return;
    device const float* vec = vectors + (gid * dim);
    float dot = 0.0f;
    uint j = 0;
    for (; j + 3 < dim; j += 4) {
        float4 v = *reinterpret_cast<device const float4*>(vec + j);
        float4 q = *reinterpret_cast<constant const float4*>(query + j);
        dot += v.x * q.x + v.y * q.y + v.z * q.z + v.w * q.w;
    }
    for (; j < dim; ++j) {
        dot += vec[j] * query[j];
    }
    out_scores[gid] = dot;
}

kernel void vector_l2_distance(device const float* vectors [[buffer(0)]],
                               constant const float* query [[buffer(1)]],
                               constant uint& dim [[buffer(2)]],
                               constant uint& num_vectors [[buffer(3)]],
                               device float* out_scores [[buffer(4)]],
                               uint gid [[thread_position_in_grid]]) {
    if (gid >= num_vectors) return;
    device const float* vec = vectors + (gid * dim);
    float dist_sq = 0.0f;
    uint j = 0;
    for (; j + 3 < dim; j += 4) {
        float4 v = *reinterpret_cast<device const float4*>(vec + j);
        float4 q = *reinterpret_cast<constant const float4*>(query + j);
        float4 diff = v - q;
        dist_sq += diff.x * diff.x + diff.y * diff.y + diff.z * diff.z + diff.w * diff.w;
    }
    for (; j < dim; ++j) {
        float diff = vec[j] - query[j];
        dist_sq += diff * diff;
    }
    out_scores[gid] = sqrt(dist_sq);
}

kernel void gemm_tiled_float(device const float* a [[buffer(0)]],
                             device const float* b [[buffer(1)]],
                             device float* out [[buffer(2)]],
                             constant uint& M [[buffer(3)]],
                             constant uint& K [[buffer(4)]],
                             constant uint& N [[buffer(5)]],
                             uint2 gid [[thread_position_in_grid]]) {
    uint col = gid.x;
    uint row = gid.y;
    if (row < M && col < N) {
        float sum = 0.0f;
        for (uint k = 0; k < K; ++k) {
            sum += a[row * K + k] * b[k * N + col];
        }
        out[row * N + col] = sum;
    }
}
)MSL";

class MetalContext {
public:
    static MetalContext& instance() {
        static MetalContext ctx;
        return ctx;
    }

    bool is_valid() const { return device_ != nil && command_queue_ != nil; }
    id<MTLDevice> device() const { return device_; }
    id<MTLCommandQueue> queue() const { return command_queue_; }

    id<MTLComputePipelineState> get_pipeline(const std::string& name) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto it = pipelines_.find(name);
        if (it != pipelines_.end()) {
            return it->second;
        }

        if (!library_) {
            return nil;
        }

        NSString* nsName = [NSString stringWithUTF8String:name.c_str()];
        id<MTLFunction> fn = [library_ newFunctionWithName:nsName];
        if (!fn) {
            std::cerr << "[OpenKL Metal] Function not found: " << name << std::endl;
            return nil;
        }

        NSError* error = nil;
        id<MTLComputePipelineState> pipeline = [device_ newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline) {
            std::cerr << "[OpenKL Metal] Pipeline creation error for " << name << ": "
                      << [[error localizedDescription] UTF8String] << std::endl;
            return nil;
        }

        pipelines_[name] = pipeline;
        return pipeline;
    }

    id<MTLComputePipelineState> get_or_compile_dynamic_pipeline(const std::string& shader_source, const std::string& kernel_name) {
        std::lock_guard<std::mutex> lock(mutex_);
        std::string cache_key = kernel_name + "_" + std::to_string(std::hash<std::string>{}(shader_source));
        auto it = pipelines_.find(cache_key);
        if (it != pipelines_.end()) return it->second;

        NSString* source = [NSString stringWithUTF8String:shader_source.c_str()];
        NSError* error = nil;
        id<MTLLibrary> dyn_lib = [device_ newLibraryWithSource:source options:nil error:&error];
        if (!dyn_lib) {
            std::cerr << "[OpenKL Metal JIT] Dynamic shader compilation error: "
                      << [[error localizedDescription] UTF8String] << std::endl;
            return nil;
        }

        NSString* fn_name = [NSString stringWithUTF8String:kernel_name.c_str()];
        id<MTLFunction> fn = [dyn_lib newFunctionWithName:fn_name];
        if (!fn) {
            std::cerr << "[OpenKL Metal JIT] Function not found: " << kernel_name << std::endl;
            return nil;
        }

        id<MTLComputePipelineState> pipeline = [device_ newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline) {
            std::cerr << "[OpenKL Metal JIT] Pipeline creation error for " << kernel_name << ": "
                      << [[error localizedDescription] UTF8String] << std::endl;
            return nil;
        }

        pipelines_[cache_key] = pipeline;
        return pipeline;
    }

private:
    MetalContext() {
        @autoreleasepool {
            device_ = MTLCreateSystemDefaultDevice();
            if (!device_) return;

            command_queue_ = [device_ newCommandQueue];
            if (!command_queue_) return;

            NSString* source = [NSString stringWithUTF8String:METAL_SOURCE];
            NSError* error = nil;
            library_ = [device_ newLibraryWithSource:source options:nil error:&error];
            if (!library_) {
                std::cerr << "[OpenKL Metal] Shader compilation error: "
                          << [[error localizedDescription] UTF8String] << std::endl;
            }
        }
    }

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> command_queue_ = nil;
    id<MTLLibrary> library_ = nil;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines_;
    std::mutex mutex_;
};

bool is_available() {
    return MetalContext::instance().is_valid();
}

std::string get_device_name() {
    if (!is_available()) return "None";
    id<MTLDevice> dev = MetalContext::instance().device();
    return std::string([[dev name] UTF8String]);
}

int get_device_count() {
    @autoreleasepool {
        NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices();
        if (!devices || devices.count == 0) {
            return is_available() ? 1 : 0;
        }
        return static_cast<int>(devices.count);
    }
}

std::vector<std::string> get_device_names() {
    std::vector<std::string> names;
    @autoreleasepool {
        NSArray<id<MTLDevice>>* devices = MTLCopyAllDevices();
        if (!devices || devices.count == 0) {
            if (is_available()) names.push_back(get_device_name());
            return names;
        }
        for (id<MTLDevice> dev in devices) {
            names.push_back([[dev name] UTF8String]);
        }
    }
    return names;
}

double multi_stream_sum_float(const void* data, size_t count, int num_streams) {
    if (count == 0 || !is_available()) return 0.0;
    if (num_streams <= 1 || count < 2048) {
        return sum_float(data, count, nullptr);
    }

    size_t chunk_size = (count + num_streams - 1) / num_streams;
    const float* f_data = reinterpret_cast<const float*>(data);
    double total = 0.0;

    for (int s = 0; s < num_streams; ++s) {
        size_t start = s * chunk_size;
        if (start >= count) break;
        size_t cur_len = std::min(chunk_size, count - start);
        total += sum_float(f_data + start, cur_len, nullptr);
    }
    return total;
}

void multi_stream_add_float(const void* a, const void* b, void* out, size_t count, int num_streams) {
    if (count == 0 || !is_available()) return;
    if (num_streams <= 1 || count < 2048) {
        add_float(a, b, out, count);
        return;
    }

    size_t chunk_size = (count + num_streams - 1) / num_streams;
    const float* fa = reinterpret_cast<const float*>(a);
    const float* fb = reinterpret_cast<const float*>(b);
    float* fout = reinterpret_cast<float*>(out);

    for (int s = 0; s < num_streams; ++s) {
        size_t start = s * chunk_size;
        if (start >= count) break;
        size_t cur_len = std::min(chunk_size, count - start);
        add_float(fa + start, fb + start, fout + start, cur_len);
    }
}

void* allocate_buffer(size_t bytes, void** out_native_handle) {
    if (!is_available() || bytes == 0) {
        if (out_native_handle) *out_native_handle = nullptr;
        return nullptr;
    }

    @autoreleasepool {
        id<MTLDevice> dev = MetalContext::instance().device();
        id<MTLBuffer> buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!buf) {
            if (out_native_handle) *out_native_handle = nullptr;
            return nullptr;
        }

        if (out_native_handle) {
            *out_native_handle = (__bridge_retained void*)buf;
        }
        return [buf contents];
    }
}

void free_buffer(void* native_handle) {
    if (native_handle) {
        id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)native_handle;
        (void)buf;
    }
}

static id<MTLBuffer> get_or_create_buffer(id<MTLDevice> dev, const void* data, size_t bytes, void* handle) {
    if (handle) {
        return (__bridge id<MTLBuffer>)handle;
    }
    return [dev newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
}

// ==============================================================================
// Reductions
// ==============================================================================

double sum_float(const void* data, size_t count, void* mtl_buf_handle) {
    if (count == 0 || !is_available()) return 0.0;

    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        id<MTLDevice> dev = ctx.device();
        id<MTLComputePipelineState> pipeline = ctx.get_pipeline("sum_float");
        if (!pipeline) return 0.0;

        id<MTLBuffer> in_buf = get_or_create_buffer(dev, data, count * sizeof(float), mtl_buf_handle);

        NSUInteger threads_per_group = std::min((NSUInteger)256, pipeline.maxTotalThreadsPerThreadgroup);
        NSUInteger num_groups = (count + threads_per_group - 1) / threads_per_group;

        id<MTLBuffer> partial_buf = [dev newBufferWithLength:num_groups * sizeof(float)
                                                     options:MTLResourceStorageModeShared];

        uint32_t n = static_cast<uint32_t>(count);

        id<MTLCommandBuffer> cmd = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:pipeline];
        [enc setBuffer:in_buf offset:0 atIndex:0];
        [enc setBuffer:partial_buf offset:0 atIndex:1];
        [enc setBytes:&n length:sizeof(uint32_t) atIndex:2];
        [enc setThreadgroupMemoryLength:threads_per_group * sizeof(float) atIndex:0];

        MTLSize gridSize = MTLSizeMake(num_groups * threads_per_group, 1, 1);
        MTLSize groupSize = MTLSizeMake(threads_per_group, 1, 1);

        [enc dispatchThreads:gridSize threadsPerThreadgroup:groupSize];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        const float* partials = (const float*)[partial_buf contents];
        double total = 0.0;
        for (NSUInteger i = 0; i < num_groups; ++i) total += partials[i];
        return total;
    }
}

double sum_int32(const void* data, size_t count, void* mtl_buf_handle) {
    if (count == 0 || !is_available()) return 0.0;

    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        id<MTLDevice> dev = ctx.device();
        id<MTLComputePipelineState> pipeline = ctx.get_pipeline("sum_int32");
        if (!pipeline) return 0.0;

        id<MTLBuffer> in_buf = get_or_create_buffer(dev, data, count * sizeof(int32_t), mtl_buf_handle);

        NSUInteger threads_per_group = std::min((NSUInteger)256, pipeline.maxTotalThreadsPerThreadgroup);
        NSUInteger num_groups = (count + threads_per_group - 1) / threads_per_group;

        id<MTLBuffer> partial_buf = [dev newBufferWithLength:num_groups * sizeof(int32_t)
                                                     options:MTLResourceStorageModeShared];

        uint32_t n = static_cast<uint32_t>(count);

        id<MTLCommandBuffer> cmd = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:pipeline];
        [enc setBuffer:in_buf offset:0 atIndex:0];
        [enc setBuffer:partial_buf offset:0 atIndex:1];
        [enc setBytes:&n length:sizeof(uint32_t) atIndex:2];
        [enc setThreadgroupMemoryLength:threads_per_group * sizeof(int32_t) atIndex:0];

        MTLSize gridSize = MTLSizeMake(num_groups * threads_per_group, 1, 1);
        MTLSize groupSize = MTLSizeMake(threads_per_group, 1, 1);

        [enc dispatchThreads:gridSize threadsPerThreadgroup:groupSize];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        const int32_t* partials = (const int32_t*)[partial_buf contents];
        int64_t total = 0;
        for (NSUInteger i = 0; i < num_groups; ++i) total += partials[i];
        return static_cast<double>(total);
    }
}

double sum_double(const void* data, size_t count, void* mtl_buf_handle) {
    (void)mtl_buf_handle;
    const double* p = static_cast<const double*>(data);
    double total = 0.0;
    for (size_t i = 0; i < count; ++i) total += p[i];
    return total;
}

double sum_int64(const void* data, size_t count, void* mtl_buf_handle) {
    (void)mtl_buf_handle;
    const int64_t* p = static_cast<const int64_t*>(data);
    int64_t total = 0;
    for (size_t i = 0; i < count; ++i) total += p[i];
    return static_cast<double>(total);
}

double min_float(const void* data, size_t count, void* mtl_buf_handle) {
    if (count == 0 || !is_available()) return std::numeric_limits<double>::quiet_NaN();

    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        id<MTLDevice> dev = ctx.device();
        id<MTLComputePipelineState> pipeline = ctx.get_pipeline("min_float");
        if (!pipeline) return std::numeric_limits<double>::quiet_NaN();

        id<MTLBuffer> in_buf = get_or_create_buffer(dev, data, count * sizeof(float), mtl_buf_handle);

        NSUInteger threads_per_group = std::min((NSUInteger)256, pipeline.maxTotalThreadsPerThreadgroup);
        NSUInteger num_groups = (count + threads_per_group - 1) / threads_per_group;

        id<MTLBuffer> partial_buf = [dev newBufferWithLength:num_groups * sizeof(float)
                                                     options:MTLResourceStorageModeShared];

        uint32_t n = static_cast<uint32_t>(count);

        id<MTLCommandBuffer> cmd = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:pipeline];
        [enc setBuffer:in_buf offset:0 atIndex:0];
        [enc setBuffer:partial_buf offset:0 atIndex:1];
        [enc setBytes:&n length:sizeof(uint32_t) atIndex:2];
        [enc setThreadgroupMemoryLength:threads_per_group * sizeof(float) atIndex:0];

        MTLSize gridSize = MTLSizeMake(num_groups * threads_per_group, 1, 1);
        MTLSize groupSize = MTLSizeMake(threads_per_group, 1, 1);

        [enc dispatchThreads:gridSize threadsPerThreadgroup:groupSize];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        const float* partials = (const float*)[partial_buf contents];
        float val = partials[0];
        for (NSUInteger i = 1; i < num_groups; ++i) {
            if (partials[i] < val) val = partials[i];
        }
        return static_cast<double>(val);
    }
}

double max_float(const void* data, size_t count, void* mtl_buf_handle) {
    if (count == 0 || !is_available()) return std::numeric_limits<double>::quiet_NaN();

    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        id<MTLDevice> dev = ctx.device();
        id<MTLComputePipelineState> pipeline = ctx.get_pipeline("max_float");
        if (!pipeline) return std::numeric_limits<double>::quiet_NaN();

        id<MTLBuffer> in_buf = get_or_create_buffer(dev, data, count * sizeof(float), mtl_buf_handle);

        NSUInteger threads_per_group = std::min((NSUInteger)256, pipeline.maxTotalThreadsPerThreadgroup);
        NSUInteger num_groups = (count + threads_per_group - 1) / threads_per_group;

        id<MTLBuffer> partial_buf = [dev newBufferWithLength:num_groups * sizeof(float)
                                                     options:MTLResourceStorageModeShared];

        uint32_t n = static_cast<uint32_t>(count);

        id<MTLCommandBuffer> cmd = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:pipeline];
        [enc setBuffer:in_buf offset:0 atIndex:0];
        [enc setBuffer:partial_buf offset:0 atIndex:1];
        [enc setBytes:&n length:sizeof(uint32_t) atIndex:2];
        [enc setThreadgroupMemoryLength:threads_per_group * sizeof(float) atIndex:0];

        MTLSize gridSize = MTLSizeMake(num_groups * threads_per_group, 1, 1);
        MTLSize groupSize = MTLSizeMake(threads_per_group, 1, 1);

        [enc dispatchThreads:gridSize threadsPerThreadgroup:groupSize];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        const float* partials = (const float*)[partial_buf contents];
        float val = partials[0];
        for (NSUInteger i = 1; i < num_groups; ++i) {
            if (partials[i] > val) val = partials[i];
        }
        return static_cast<double>(val);
    }
}

// ==============================================================================
// Helper Dispatchers
// ==============================================================================

static void dispatch_binary_float(const char* kernel_name,
                                  const void* a, const void* b, void* out, size_t count,
                                  void* handle_a, void* handle_b, void* handle_out) {
    if (count == 0 || !is_available()) return;

    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        id<MTLDevice> dev = ctx.device();
        id<MTLComputePipelineState> pipeline = ctx.get_pipeline(kernel_name);
        if (!pipeline) return;

        size_t bytes = count * sizeof(float);
        id<MTLBuffer> buf_a = get_or_create_buffer(dev, a, bytes, handle_a);
        id<MTLBuffer> buf_b = get_or_create_buffer(dev, b, bytes, handle_b);
        id<MTLBuffer> buf_out = handle_out ? (__bridge id<MTLBuffer>)handle_out
                                           : [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];

        uint32_t n = static_cast<uint32_t>(count);

        id<MTLCommandBuffer> cmd = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:pipeline];
        [enc setBuffer:buf_a offset:0 atIndex:0];
        [enc setBuffer:buf_b offset:0 atIndex:1];
        [enc setBuffer:buf_out offset:0 atIndex:2];
        [enc setBytes:&n length:sizeof(uint32_t) atIndex:3];

        NSUInteger threads_per_group = std::min((NSUInteger)256, pipeline.maxTotalThreadsPerThreadgroup);
        MTLSize groupSize = MTLSizeMake(threads_per_group, 1, 1);
        MTLSize gridSize = MTLSizeMake(count, 1, 1);

        [enc dispatchThreads:gridSize threadsPerThreadgroup:groupSize];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        if (!handle_out) {
            std::memcpy(out, [buf_out contents], bytes);
        }
    }
}

static void dispatch_scalar_float(const char* kernel_name,
                                  const void* a, float scalar, void* out, size_t count,
                                  void* handle_a, void* handle_out) {
    if (count == 0 || !is_available()) return;

    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        id<MTLDevice> dev = ctx.device();
        id<MTLComputePipelineState> pipeline = ctx.get_pipeline(kernel_name);
        if (!pipeline) return;

        size_t bytes = count * sizeof(float);
        id<MTLBuffer> buf_a = get_or_create_buffer(dev, a, bytes, handle_a);
        id<MTLBuffer> buf_out = handle_out ? (__bridge id<MTLBuffer>)handle_out
                                           : [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];

        uint32_t n = static_cast<uint32_t>(count);

        id<MTLCommandBuffer> cmd = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:pipeline];
        [enc setBuffer:buf_a offset:0 atIndex:0];
        [enc setBytes:&scalar length:sizeof(float) atIndex:1];
        [enc setBuffer:buf_out offset:0 atIndex:2];
        [enc setBytes:&n length:sizeof(uint32_t) atIndex:3];

        NSUInteger threads_per_group = std::min((NSUInteger)256, pipeline.maxTotalThreadsPerThreadgroup);
        MTLSize groupSize = MTLSizeMake(threads_per_group, 1, 1);
        MTLSize gridSize = MTLSizeMake(count, 1, 1);

        [enc dispatchThreads:gridSize threadsPerThreadgroup:groupSize];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        if (!handle_out) {
            std::memcpy(out, [buf_out contents], bytes);
        }
    }
}

static void dispatch_unary_float(const char* kernel_name,
                                 const void* a, void* out, size_t count,
                                 void* handle_a, void* handle_out) {
    if (count == 0 || !is_available()) return;

    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        id<MTLDevice> dev = ctx.device();
        id<MTLComputePipelineState> pipeline = ctx.get_pipeline(kernel_name);
        if (!pipeline) return;

        size_t bytes = count * sizeof(float);
        id<MTLBuffer> buf_a = get_or_create_buffer(dev, a, bytes, handle_a);
        id<MTLBuffer> buf_out = handle_out ? (__bridge id<MTLBuffer>)handle_out
                                           : [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];

        uint32_t n = static_cast<uint32_t>(count);

        id<MTLCommandBuffer> cmd = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:pipeline];
        [enc setBuffer:buf_a offset:0 atIndex:0];
        [enc setBuffer:buf_out offset:0 atIndex:1];
        [enc setBytes:&n length:sizeof(uint32_t) atIndex:2];

        NSUInteger threads_per_group = std::min((NSUInteger)256, pipeline.maxTotalThreadsPerThreadgroup);
        MTLSize groupSize = MTLSizeMake(threads_per_group, 1, 1);
        MTLSize gridSize = MTLSizeMake(count, 1, 1);

        [enc dispatchThreads:gridSize threadsPerThreadgroup:groupSize];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        if (!handle_out) {
            std::memcpy(out, [buf_out contents], bytes);
        }
    }
}

static void dispatch_comparison_scalar(const char* kernel_name,
                                       const void* a, float threshold, void* out_mask, size_t count,
                                       void* handle_a, void* handle_out) {
    if (count == 0 || !is_available()) return;

    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        id<MTLDevice> dev = ctx.device();
        id<MTLComputePipelineState> pipeline = ctx.get_pipeline(kernel_name);
        if (!pipeline) return;

        size_t in_bytes = count * sizeof(float);
        size_t out_bytes = count * sizeof(uint8_t);
        id<MTLBuffer> buf_a = get_or_create_buffer(dev, a, in_bytes, handle_a);
        id<MTLBuffer> buf_out = handle_out ? (__bridge id<MTLBuffer>)handle_out
                                           : [dev newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];

        uint32_t n = static_cast<uint32_t>(count);

        id<MTLCommandBuffer> cmd = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:pipeline];
        [enc setBuffer:buf_a offset:0 atIndex:0];
        [enc setBytes:&threshold length:sizeof(float) atIndex:1];
        [enc setBuffer:buf_out offset:0 atIndex:2];
        [enc setBytes:&n length:sizeof(uint32_t) atIndex:3];

        NSUInteger threads_per_group = std::min((NSUInteger)256, pipeline.maxTotalThreadsPerThreadgroup);
        MTLSize groupSize = MTLSizeMake(threads_per_group, 1, 1);
        MTLSize gridSize = MTLSizeMake(count, 1, 1);

        [enc dispatchThreads:gridSize threadsPerThreadgroup:groupSize];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        if (!handle_out) {
            std::memcpy(out_mask, [buf_out contents], out_bytes);
        }
    }
}

static void dispatch_comparison_binary(const char* kernel_name,
                                       const void* a, const void* b, void* out_mask, size_t count,
                                       void* handle_a, void* handle_b, void* handle_out) {
    if (count == 0 || !is_available()) return;

    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        id<MTLDevice> dev = ctx.device();
        id<MTLComputePipelineState> pipeline = ctx.get_pipeline(kernel_name);
        if (!pipeline) return;

        size_t in_bytes = count * sizeof(float);
        size_t out_bytes = count * sizeof(uint8_t);
        id<MTLBuffer> buf_a = get_or_create_buffer(dev, a, in_bytes, handle_a);
        id<MTLBuffer> buf_b = get_or_create_buffer(dev, b, in_bytes, handle_b);
        id<MTLBuffer> buf_out = handle_out ? (__bridge id<MTLBuffer>)handle_out
                                           : [dev newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];

        uint32_t n = static_cast<uint32_t>(count);

        id<MTLCommandBuffer> cmd = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:pipeline];
        [enc setBuffer:buf_a offset:0 atIndex:0];
        [enc setBuffer:buf_b offset:0 atIndex:1];
        [enc setBuffer:buf_out offset:0 atIndex:2];
        [enc setBytes:&n length:sizeof(uint32_t) atIndex:3];

        NSUInteger threads_per_group = std::min((NSUInteger)256, pipeline.maxTotalThreadsPerThreadgroup);
        MTLSize groupSize = MTLSizeMake(threads_per_group, 1, 1);
        MTLSize gridSize = MTLSizeMake(count, 1, 1);

        [enc dispatchThreads:gridSize threadsPerThreadgroup:groupSize];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        if (!handle_out) {
            std::memcpy(out_mask, [buf_out contents], out_bytes);
        }
    }
}

static void dispatch_bitwise_binary(const char* kernel_name,
                                    const void* a, const void* b, void* out, size_t count,
                                    void* handle_a, void* handle_b, void* handle_out) {
    if (count == 0 || !is_available()) return;

    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        id<MTLDevice> dev = ctx.device();
        id<MTLComputePipelineState> pipeline = ctx.get_pipeline(kernel_name);
        if (!pipeline) return;

        size_t bytes = count * sizeof(uint8_t);
        id<MTLBuffer> buf_a = get_or_create_buffer(dev, a, bytes, handle_a);
        id<MTLBuffer> buf_b = get_or_create_buffer(dev, b, bytes, handle_b);
        id<MTLBuffer> buf_out = handle_out ? (__bridge id<MTLBuffer>)handle_out
                                           : [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];

        uint32_t n = static_cast<uint32_t>(count);

        id<MTLCommandBuffer> cmd = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:pipeline];
        [enc setBuffer:buf_a offset:0 atIndex:0];
        [enc setBuffer:buf_b offset:0 atIndex:1];
        [enc setBuffer:buf_out offset:0 atIndex:2];
        [enc setBytes:&n length:sizeof(uint32_t) atIndex:3];

        NSUInteger threads_per_group = std::min((NSUInteger)256, pipeline.maxTotalThreadsPerThreadgroup);
        MTLSize groupSize = MTLSizeMake(threads_per_group, 1, 1);
        MTLSize gridSize = MTLSizeMake(count, 1, 1);

        [enc dispatchThreads:gridSize threadsPerThreadgroup:groupSize];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        if (!handle_out) {
            std::memcpy(out, [buf_out contents], bytes);
        }
    }
}

static void dispatch_bitwise_not(const char* kernel_name,
                                 const void* a, void* out, size_t count,
                                 void* handle_a, void* handle_out) {
    if (count == 0 || !is_available()) return;

    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        id<MTLDevice> dev = ctx.device();
        id<MTLComputePipelineState> pipeline = ctx.get_pipeline(kernel_name);
        if (!pipeline) return;

        size_t bytes = count * sizeof(uint8_t);
        id<MTLBuffer> buf_a = get_or_create_buffer(dev, a, bytes, handle_a);
        id<MTLBuffer> buf_out = handle_out ? (__bridge id<MTLBuffer>)handle_out
                                           : [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];

        uint32_t n = static_cast<uint32_t>(count);

        id<MTLCommandBuffer> cmd = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:pipeline];
        [enc setBuffer:buf_a offset:0 atIndex:0];
        [enc setBuffer:buf_out offset:0 atIndex:1];
        [enc setBytes:&n length:sizeof(uint32_t) atIndex:2];

        NSUInteger threads_per_group = std::min((NSUInteger)256, pipeline.maxTotalThreadsPerThreadgroup);
        MTLSize groupSize = MTLSizeMake(threads_per_group, 1, 1);
        MTLSize gridSize = MTLSizeMake(count, 1, 1);

        [enc dispatchThreads:gridSize threadsPerThreadgroup:groupSize];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        if (!handle_out) {
            std::memcpy(out, [buf_out contents], bytes);
        }
    }
}

// ==============================================================================
// Arithmetic Exports
// ==============================================================================

void add_float(const void* a, const void* b, void* out, size_t count,
               void* handle_a, void* handle_b, void* handle_out) {
    dispatch_binary_float("add_float", a, b, out, count, handle_a, handle_b, handle_out);
}

void subtract_float(const void* a, const void* b, void* out, size_t count,
                    void* handle_a, void* handle_b, void* handle_out) {
    dispatch_binary_float("subtract_float", a, b, out, count, handle_a, handle_b, handle_out);
}

void multiply_float(const void* a, const void* b, void* out, size_t count,
                    void* handle_a, void* handle_b, void* handle_out) {
    dispatch_binary_float("multiply_float", a, b, out, count, handle_a, handle_b, handle_out);
}

void divide_float(const void* a, const void* b, void* out, size_t count,
                  void* handle_a, void* handle_b, void* handle_out) {
    dispatch_binary_float("divide_float", a, b, out, count, handle_a, handle_b, handle_out);
}

void modulo_float(const void* a, const void* b, void* out, size_t count,
                  void* handle_a, void* handle_b, void* handle_out) {
    dispatch_binary_float("modulo_float", a, b, out, count, handle_a, handle_b, handle_out);
}

void power_float(const void* a, const void* b, void* out, size_t count,
                 void* handle_a, void* handle_b, void* handle_out) {
    dispatch_binary_float("power_float", a, b, out, count, handle_a, handle_b, handle_out);
}

void add_scalar_float(const void* a, float scalar, void* out, size_t count,
                      void* handle_a, void* handle_out) {
    dispatch_scalar_float("add_scalar_float", a, scalar, out, count, handle_a, handle_out);
}

void subtract_scalar_float(const void* a, float scalar, void* out, size_t count,
                           void* handle_a, void* handle_out) {
    dispatch_scalar_float("subtract_scalar_float", a, scalar, out, count, handle_a, handle_out);
}

void rsubtract_scalar_float(const void* a, float scalar, void* out, size_t count,
                            void* handle_a, void* handle_out) {
    dispatch_scalar_float("rsubtract_scalar_float", a, scalar, out, count, handle_a, handle_out);
}

void multiply_scalar_float(const void* a, float scalar, void* out, size_t count,
                           void* handle_a, void* handle_out) {
    dispatch_scalar_float("multiply_scalar_float", a, scalar, out, count, handle_a, handle_out);
}

void divide_scalar_float(const void* a, float scalar, void* out, size_t count,
                         void* handle_a, void* handle_out) {
    dispatch_scalar_float("divide_scalar_float", a, scalar, out, count, handle_a, handle_out);
}

void rdivide_scalar_float(const void* a, float scalar, void* out, size_t count,
                          void* handle_a, void* handle_out) {
    dispatch_scalar_float("rdivide_scalar_float", a, scalar, out, count, handle_a, handle_out);
}

void modulo_scalar_float(const void* a, float scalar, void* out, size_t count,
                         void* handle_a, void* handle_out) {
    dispatch_scalar_float("modulo_scalar_float", a, scalar, out, count, handle_a, handle_out);
}

void power_scalar_float(const void* a, float scalar, void* out, size_t count,
                        void* handle_a, void* handle_out) {
    dispatch_scalar_float("power_scalar_float", a, scalar, out, count, handle_a, handle_out);
}

void rpower_scalar_float(const void* a, float scalar, void* out, size_t count,
                         void* handle_a, void* handle_out) {
    dispatch_scalar_float("rpower_scalar_float", a, scalar, out, count, handle_a, handle_out);
}

// ==============================================================================
// Unary Math Exports
// ==============================================================================

void abs_float(const void* a, void* out, size_t count, void* handle_a, void* handle_out) {
    dispatch_unary_float("abs_float", a, out, count, handle_a, handle_out);
}

void sqrt_float(const void* a, void* out, size_t count, void* handle_a, void* handle_out) {
    dispatch_unary_float("sqrt_float", a, out, count, handle_a, handle_out);
}

void exp_float(const void* a, void* out, size_t count, void* handle_a, void* handle_out) {
    dispatch_unary_float("exp_float", a, out, count, handle_a, handle_out);
}

void log_float(const void* a, void* out, size_t count, void* handle_a, void* handle_out) {
    dispatch_unary_float("log_float", a, out, count, handle_a, handle_out);
}

// ==============================================================================
// Comparisons Exports
// ==============================================================================

void greater_than_float(const void* a, float threshold, void* out_mask, size_t count,
                        void* handle_a, void* handle_out) {
    dispatch_comparison_scalar("greater_than_float", a, threshold, out_mask, count, handle_a, handle_out);
}

void greater_equal_float(const void* a, float threshold, void* out_mask, size_t count,
                         void* handle_a, void* handle_out) {
    dispatch_comparison_scalar("greater_equal_float", a, threshold, out_mask, count, handle_a, handle_out);
}

void less_than_float(const void* a, float threshold, void* out_mask, size_t count,
                     void* handle_a, void* handle_out) {
    dispatch_comparison_scalar("less_than_float", a, threshold, out_mask, count, handle_a, handle_out);
}

void less_equal_float(const void* a, float threshold, void* out_mask, size_t count,
                      void* handle_a, void* handle_out) {
    dispatch_comparison_scalar("less_equal_float", a, threshold, out_mask, count, handle_a, handle_out);
}

void equal_float(const void* a, float threshold, void* out_mask, size_t count,
                 void* handle_a, void* handle_out) {
    dispatch_comparison_scalar("equal_float", a, threshold, out_mask, count, handle_a, handle_out);
}

void not_equal_float(const void* a, float threshold, void* out_mask, size_t count,
                     void* handle_a, void* handle_out) {
    dispatch_comparison_scalar("not_equal_float", a, threshold, out_mask, count, handle_a, handle_out);
}

void greater_than_binary_float(const void* a, const void* b, void* out_mask, size_t count,
                               void* handle_a, void* handle_b, void* handle_out) {
    dispatch_comparison_binary("greater_than_binary_float", a, b, out_mask, count, handle_a, handle_b, handle_out);
}

void greater_equal_binary_float(const void* a, const void* b, void* out_mask, size_t count,
                                void* handle_a, void* handle_b, void* handle_out) {
    dispatch_comparison_binary("greater_equal_binary_float", a, b, out_mask, count, handle_a, handle_b, handle_out);
}

void less_than_binary_float(const void* a, const void* b, void* out_mask, size_t count,
                            void* handle_a, void* handle_b, void* handle_out) {
    dispatch_comparison_binary("less_than_binary_float", a, b, out_mask, count, handle_a, handle_b, handle_out);
}

void less_equal_binary_float(const void* a, const void* b, void* out_mask, size_t count,
                             void* handle_a, void* handle_b, void* handle_out) {
    dispatch_comparison_binary("less_equal_binary_float", a, b, out_mask, count, handle_a, handle_b, handle_out);
}

void equal_binary_float(const void* a, const void* b, void* out_mask, size_t count,
                        void* handle_a, void* handle_b, void* handle_out) {
    dispatch_comparison_binary("equal_binary_float", a, b, out_mask, count, handle_a, handle_b, handle_out);
}

void not_equal_binary_float(const void* a, const void* b, void* out_mask, size_t count,
                            void* handle_a, void* handle_b, void* handle_out) {
    dispatch_comparison_binary("not_equal_binary_float", a, b, out_mask, count, handle_a, handle_b, handle_out);
}

// ==============================================================================
// Boolean & Bitwise Exports
// ==============================================================================

void bitwise_and_u8(const void* a, const void* b, void* out, size_t count,
                    void* handle_a, void* handle_b, void* handle_out) {
    dispatch_bitwise_binary("bitwise_and_u8", a, b, out, count, handle_a, handle_b, handle_out);
}

void bitwise_or_u8(const void* a, const void* b, void* out, size_t count,
                   void* handle_a, void* handle_b, void* handle_out) {
    dispatch_bitwise_binary("bitwise_or_u8", a, b, out, count, handle_a, handle_b, handle_out);
}

void bitwise_xor_u8(const void* a, const void* b, void* out, size_t count,
                    void* handle_a, void* handle_b, void* handle_out) {
    dispatch_bitwise_binary("bitwise_xor_u8", a, b, out, count, handle_a, handle_b, handle_out);
}

void bitwise_not_u8(const void* a, void* out, size_t count,
                    void* handle_a, void* handle_out) {
    dispatch_bitwise_not("bitwise_not_u8", a, out, count, handle_a, handle_out);
}

// ==============================================================================
// Runtime JIT Shader Codegen & Execution
// ==============================================================================

bool compile_and_run_unary_msl(const void* in, void* out, size_t count,
                               const std::string& expression,
                               void* handle_in, void* handle_out) {
    if (count == 0 || !is_available()) return false;

    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        id<MTLDevice> dev = ctx.device();

        std::size_t h = std::hash<std::string>{}(expression);
        std::string kernel_name = "dyn_unary_" + std::to_string(h);

        std::string source =
            "#include <metal_stdlib>\n"
            "using namespace metal;\n\n"
            "kernel void " + kernel_name + "(\n"
            "    device const float* in [[buffer(0)]],\n"
            "    device float* out [[buffer(1)]],\n"
            "    constant uint& n [[buffer(2)]],\n"
            "    uint gid [[thread_position_in_grid]])\n"
            "{\n"
            "    if (gid >= n) return;\n"
            "    float x = in[gid];\n"
            "    out[gid] = static_cast<float>(" + expression + ");\n"
            "}\n";

        id<MTLComputePipelineState> pipeline = ctx.get_or_compile_dynamic_pipeline(source, kernel_name);
        if (!pipeline) return false;

        id<MTLBuffer> in_buf = get_or_create_buffer(dev, in, count * sizeof(float), handle_in);
        id<MTLBuffer> out_buf = get_or_create_buffer(dev, out, count * sizeof(float), handle_out);

        id<MTLCommandBuffer> cmd = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        uint32_t n = static_cast<uint32_t>(count);
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:in_buf offset:0 atIndex:0];
        [enc setBuffer:out_buf offset:0 atIndex:1];
        [enc setBytes:&n length:sizeof(uint32_t) atIndex:2];

        NSUInteger threads_per_group = std::min((NSUInteger)256, pipeline.maxTotalThreadsPerThreadgroup);
        NSUInteger num_groups = (count + threads_per_group - 1) / threads_per_group;
        MTLSize gridSize = MTLSizeMake(num_groups * threads_per_group, 1, 1);
        MTLSize groupSize = MTLSizeMake(threads_per_group, 1, 1);

        [enc dispatchThreads:gridSize threadsPerThreadgroup:groupSize];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        if (!handle_out) {
            std::memcpy(out, [out_buf contents], count * sizeof(float));
        }
        return true;
    }
}

bool compile_and_run_binary_msl(const void* in_a, const void* in_b, void* out, size_t count,
                                const std::string& expression,
                                void* handle_in_a, void* handle_in_b, void* handle_out) {
    if (count == 0 || !is_available()) return false;

    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        id<MTLDevice> dev = ctx.device();

        std::size_t h = std::hash<std::string>{}(expression);
        std::string kernel_name = "dyn_binary_" + std::to_string(h);

        std::string source =
            "#include <metal_stdlib>\n"
            "using namespace metal;\n\n"
            "kernel void " + kernel_name + "(\n"
            "    device const float* in_a [[buffer(0)]],\n"
            "    device const float* in_b [[buffer(1)]],\n"
            "    device float* out [[buffer(2)]],\n"
            "    constant uint& n [[buffer(3)]],\n"
            "    uint gid [[thread_position_in_grid]])\n"
            "{\n"
            "    if (gid >= n) return;\n"
            "    float a = in_a[gid];\n"
            "    float b = in_b[gid];\n"
            "    out[gid] = static_cast<float>(" + expression + ");\n"
            "}\n";

        id<MTLComputePipelineState> pipeline = ctx.get_or_compile_dynamic_pipeline(source, kernel_name);
        if (!pipeline) return false;

        id<MTLBuffer> in_buf_a = get_or_create_buffer(dev, in_a, count * sizeof(float), handle_in_a);
        id<MTLBuffer> in_buf_b = get_or_create_buffer(dev, in_b, count * sizeof(float), handle_in_b);
        id<MTLBuffer> out_buf = get_or_create_buffer(dev, out, count * sizeof(float), handle_out);

        id<MTLCommandBuffer> cmd = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        uint32_t n = static_cast<uint32_t>(count);
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:in_buf_a offset:0 atIndex:0];
        [enc setBuffer:in_buf_b offset:0 atIndex:1];
        [enc setBuffer:out_buf offset:0 atIndex:2];
        [enc setBytes:&n length:sizeof(uint32_t) atIndex:3];

        NSUInteger threads_per_group = std::min((NSUInteger)256, pipeline.maxTotalThreadsPerThreadgroup);
        NSUInteger num_groups = (count + threads_per_group - 1) / threads_per_group;
        MTLSize gridSize = MTLSizeMake(num_groups * threads_per_group, 1, 1);
        MTLSize groupSize = MTLSizeMake(threads_per_group, 1, 1);

        [enc dispatchThreads:gridSize threadsPerThreadgroup:groupSize];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        if (!handle_out) {
            std::memcpy(out, [out_buf contents], count * sizeof(float));
        }
        return true;
    }
}

bool compile_and_run_multi_msl(const std::vector<const void*>& in_ptrs, void* out, size_t count,
                               const std::string& expression,
                               const std::vector<void*>& in_handles,
                               void* handle_out) {
    if (count == 0 || !is_available() || in_ptrs.empty()) return false;

    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        id<MTLDevice> dev = ctx.device();

        std::size_t h = std::hash<std::string>{}(expression + std::to_string(in_ptrs.size()));
        std::string kernel_name = "dyn_multi_" + std::to_string(h);

        std::string params_str;
        std::string unpack_str;
        for (size_t i = 0; i < in_ptrs.size(); ++i) {
            params_str += "    device const float* in_" + std::to_string(i) + " [[buffer(" + std::to_string(i) + ")]],\n";
            unpack_str += "    float c" + std::to_string(i) + " = in_" + std::to_string(i) + "[gid];\n";
        }
        size_t out_idx = in_ptrs.size();
        size_t n_idx = out_idx + 1;

        std::string source =
            "#include <metal_stdlib>\n"
            "using namespace metal;\n\n"
            "kernel void " + kernel_name + "(\n"
            + params_str +
            "    device float* out [[buffer(" + std::to_string(out_idx) + ")]],\n"
            "    constant uint& n [[buffer(" + std::to_string(n_idx) + ")]],\n"
            "    uint gid [[thread_position_in_grid]])\n"
            "{\n"
            "    if (gid >= n) return;\n"
            + unpack_str +
            "    out[gid] = static_cast<float>(" + expression + ");\n"
            "}\n";

        id<MTLComputePipelineState> pipeline = ctx.get_or_compile_dynamic_pipeline(source, kernel_name);
        if (!pipeline) return false;

        std::vector<id<MTLBuffer>> bufs;
        for (size_t i = 0; i < in_ptrs.size(); ++i) {
            void* h_in = (i < in_handles.size()) ? in_handles[i] : nullptr;
            bufs.push_back(get_or_create_buffer(dev, in_ptrs[i], count * sizeof(float), h_in));
        }
        id<MTLBuffer> out_buf = get_or_create_buffer(dev, out, count * sizeof(float), handle_out);

        id<MTLCommandBuffer> cmd = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        uint32_t n = static_cast<uint32_t>(count);
        [enc setComputePipelineState:pipeline];
        for (size_t i = 0; i < bufs.size(); ++i) {
            [enc setBuffer:bufs[i] offset:0 atIndex:i];
        }
        [enc setBuffer:out_buf offset:0 atIndex:out_idx];
        [enc setBytes:&n length:sizeof(uint32_t) atIndex:n_idx];

        NSUInteger threads_per_group = std::min((NSUInteger)256, pipeline.maxTotalThreadsPerThreadgroup);
        NSUInteger num_groups = (count + threads_per_group - 1) / threads_per_group;
        MTLSize gridSize = MTLSizeMake(num_groups * threads_per_group, 1, 1);
        MTLSize groupSize = MTLSizeMake(threads_per_group, 1, 1);

        [enc dispatchThreads:gridSize threadsPerThreadgroup:groupSize];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        if (!handle_out) {
            std::memcpy(out, [out_buf contents], count * sizeof(float));
        }
        return true;
    }
}

bool compile_and_run_fused_msl(const std::string& shader_source,
                               const std::string& kernel_name,
                               const std::vector<const void*>& in_ptrs,
                               const std::vector<size_t>& in_bytes,
                               const std::vector<void*>& out_ptrs,
                               const std::vector<size_t>& out_bytes,
                               size_t count,
                               void* agg_reduction_ptr,
                               size_t agg_bytes) {
    if (count == 0 || !is_available()) return false;

    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        id<MTLDevice> dev = ctx.device();

        id<MTLComputePipelineState> pipeline = ctx.get_or_compile_dynamic_pipeline(shader_source, kernel_name);
        if (!pipeline) return false;

        std::vector<id<MTLBuffer>> in_bufs;
        in_bufs.reserve(in_ptrs.size());
        for (size_t i = 0; i < in_ptrs.size(); ++i) {
            size_t sz = in_bytes[i];
            id<MTLBuffer> b = get_or_create_buffer(dev, in_ptrs[i], sz, nullptr);
            in_bufs.push_back(b);
        }

        std::vector<id<MTLBuffer>> out_bufs;
        out_bufs.reserve(out_ptrs.size());
        for (size_t j = 0; j < out_ptrs.size(); ++j) {
            size_t sz = out_bytes[j];
            id<MTLBuffer> b = get_or_create_buffer(dev, out_ptrs[j], sz, nullptr);
            out_bufs.push_back(b);
        }

        id<MTLBuffer> agg_buf = nil;
        if (agg_reduction_ptr && agg_bytes > 0) {
            agg_buf = get_or_create_buffer(dev, agg_reduction_ptr, agg_bytes, nullptr);
        }

        id<MTLCommandBuffer> cmd = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:pipeline];

        size_t buf_idx = 0;
        for (size_t i = 0; i < in_bufs.size(); ++i) {
            [enc setBuffer:in_bufs[i] offset:0 atIndex:buf_idx++];
        }
        for (size_t j = 0; j < out_bufs.size(); ++j) {
            [enc setBuffer:out_bufs[j] offset:0 atIndex:buf_idx++];
        }

        uint32_t n = static_cast<uint32_t>(count);
        [enc setBytes:&n length:sizeof(uint32_t) atIndex:buf_idx++];

        if (agg_buf) {
            [enc setBuffer:agg_buf offset:0 atIndex:buf_idx++];
        }

        NSUInteger threads_per_group = std::min((NSUInteger)256, pipeline.maxTotalThreadsPerThreadgroup);
        NSUInteger num_groups = (count + threads_per_group - 1) / threads_per_group;
        MTLSize gridSize = MTLSizeMake(num_groups * threads_per_group, 1, 1);
        MTLSize groupSize = MTLSizeMake(threads_per_group, 1, 1);

        [enc dispatchThreads:gridSize threadsPerThreadgroup:groupSize];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        for (size_t j = 0; j < out_ptrs.size(); ++j) {
            std::memcpy(out_ptrs[j], [out_bufs[j] contents], out_bytes[j]);
        }
        if (agg_buf && agg_reduction_ptr) {
            std::memcpy(agg_reduction_ptr, [agg_buf contents], agg_bytes);
        }

        return true;
    }
}

void* map_file_to_metal_buffer(int fd, size_t offset, size_t length, void** out_native_handle) {
    if (!is_available() || length == 0 || fd < 0) {
        if (out_native_handle) *out_native_handle = nullptr;
        return nullptr;
    }

    long page_size = sysconf(_SC_PAGESIZE);
    size_t page_offset = (offset / page_size) * page_size;
    size_t offset_diff = offset - page_offset;
    size_t map_len = ((length + offset_diff + page_size - 1) / page_size) * page_size;

    void* mapped_ptr = mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, page_offset);
    if (mapped_ptr == MAP_FAILED) {
        if (out_native_handle) *out_native_handle = nullptr;
        return nullptr;
    }

    madvise(mapped_ptr, map_len, MADV_WILLNEED | MADV_SEQUENTIAL);

    @autoreleasepool {
        id<MTLDevice> dev = MetalContext::instance().device();
        id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:mapped_ptr
                                                   length:map_len
                                                  options:MTLResourceStorageModeShared
                                              deallocator:^(void* pointer, NSUInteger len) {
            munmap(pointer, len);
        }];
        if (!buf) {
            munmap(mapped_ptr, map_len);
            if (out_native_handle) *out_native_handle = nullptr;
            return nullptr;
        }

        if (out_native_handle) {
            *out_native_handle = (__bridge_retained void*)buf;
        }
        return static_cast<char*>([buf contents]) + offset_diff;
    }
}

void vector_cosine_similarity(const void* vectors, const float* query, float query_norm,
                              uint32_t dim, uint32_t num_vectors, void* out_scores,
                              void* handle_vectors, void* handle_out) {
    if (num_vectors == 0 || !is_available()) return;

    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        id<MTLDevice> dev = ctx.device();
        id<MTLComputePipelineState> pipeline = ctx.get_pipeline("vector_cosine_similarity");
        if (!pipeline) return;

        size_t total_vec_bytes = static_cast<size_t>(num_vectors) * dim * sizeof(float);
        id<MTLBuffer> buf_vec = get_or_create_buffer(dev, vectors, total_vec_bytes, handle_vectors);
        id<MTLBuffer> buf_out = get_or_create_buffer(dev, out_scores, num_vectors * sizeof(float), handle_out);

        id<MTLCommandBuffer> cmd = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:pipeline];
        [enc setBuffer:buf_vec offset:0 atIndex:0];
        [enc setBytes:query length:dim * sizeof(float) atIndex:1];
        [enc setBytes:&query_norm length:sizeof(float) atIndex:2];
        [enc setBytes:&dim length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&num_vectors length:sizeof(uint32_t) atIndex:4];
        [enc setBuffer:buf_out offset:0 atIndex:5];

        NSUInteger threads_per_group = std::min((NSUInteger)256, pipeline.maxTotalThreadsPerThreadgroup);
        NSUInteger num_groups = (num_vectors + threads_per_group - 1) / threads_per_group;
        MTLSize gridSize = MTLSizeMake(num_groups * threads_per_group, 1, 1);
        MTLSize groupSize = MTLSizeMake(threads_per_group, 1, 1);

        [enc dispatchThreads:gridSize threadsPerThreadgroup:groupSize];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        if (!handle_out) {
            std::memcpy(out_scores, [buf_out contents], num_vectors * sizeof(float));
        }
    }
}

void vector_dot_product(const void* vectors, const float* query,
                        uint32_t dim, uint32_t num_vectors, void* out_scores,
                        void* handle_vectors, void* handle_out) {
    if (num_vectors == 0 || !is_available()) return;

    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        id<MTLDevice> dev = ctx.device();
        id<MTLComputePipelineState> pipeline = ctx.get_pipeline("vector_dot_product");
        if (!pipeline) return;

        size_t total_vec_bytes = static_cast<size_t>(num_vectors) * dim * sizeof(float);
        id<MTLBuffer> buf_vec = get_or_create_buffer(dev, vectors, total_vec_bytes, handle_vectors);
        id<MTLBuffer> buf_out = get_or_create_buffer(dev, out_scores, num_vectors * sizeof(float), handle_out);

        id<MTLCommandBuffer> cmd = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:pipeline];
        [enc setBuffer:buf_vec offset:0 atIndex:0];
        [enc setBytes:query length:dim * sizeof(float) atIndex:1];
        [enc setBytes:&dim length:sizeof(uint32_t) atIndex:2];
        [enc setBytes:&num_vectors length:sizeof(uint32_t) atIndex:3];
        [enc setBuffer:buf_out offset:0 atIndex:4];

        NSUInteger threads_per_group = std::min((NSUInteger)256, pipeline.maxTotalThreadsPerThreadgroup);
        NSUInteger num_groups = (num_vectors + threads_per_group - 1) / threads_per_group;
        MTLSize gridSize = MTLSizeMake(num_groups * threads_per_group, 1, 1);
        MTLSize groupSize = MTLSizeMake(threads_per_group, 1, 1);

        [enc dispatchThreads:gridSize threadsPerThreadgroup:groupSize];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        if (!handle_out) {
            std::memcpy(out_scores, [buf_out contents], num_vectors * sizeof(float));
        }
    }
}

void vector_l2_distance(const void* vectors, const float* query,
                        uint32_t dim, uint32_t num_vectors, void* out_scores,
                        void* handle_vectors, void* handle_out) {
    if (num_vectors == 0 || !is_available()) return;

    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        id<MTLDevice> dev = ctx.device();
        id<MTLComputePipelineState> pipeline = ctx.get_pipeline("vector_l2_distance");
        if (!pipeline) return;

        size_t total_vec_bytes = static_cast<size_t>(num_vectors) * dim * sizeof(float);
        id<MTLBuffer> buf_vec = get_or_create_buffer(dev, vectors, total_vec_bytes, handle_vectors);
        id<MTLBuffer> buf_out = get_or_create_buffer(dev, out_scores, num_vectors * sizeof(float), handle_out);

        id<MTLCommandBuffer> cmd = [ctx.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:pipeline];
        [enc setBuffer:buf_vec offset:0 atIndex:0];
        [enc setBytes:query length:dim * sizeof(float) atIndex:1];
        [enc setBytes:&dim length:sizeof(uint32_t) atIndex:2];
        [enc setBytes:&num_vectors length:sizeof(uint32_t) atIndex:3];
        [enc setBuffer:buf_out offset:0 atIndex:4];

        NSUInteger threads_per_group = std::min((NSUInteger)256, pipeline.maxTotalThreadsPerThreadgroup);
        NSUInteger num_groups = (num_vectors + threads_per_group - 1) / threads_per_group;
        MTLSize gridSize = MTLSizeMake(num_groups * threads_per_group, 1, 1);
        MTLSize groupSize = MTLSizeMake(threads_per_group, 1, 1);

        [enc dispatchThreads:gridSize threadsPerThreadgroup:groupSize];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        if (!handle_out) {
            std::memcpy(out_scores, [buf_out contents], num_vectors * sizeof(float));
        }
    }
}

void matmul_float(const void* a, const void* b, void* out,
                  size_t M, size_t K, size_t N,
                  void* handle_a, void* handle_b, void* handle_out) {
    if (M == 0 || K == 0 || N == 0 || !is_available()) return;

    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        id<MTLDevice> dev = ctx.device();
        id<MTLCommandQueue> queue = ctx.queue();

#if defined(OPENKL_ENABLE_MPS)
        if (@available(macOS 10.13, *)) {
            id<MTLBuffer> buf_a = get_or_create_buffer(dev, a, M * K * sizeof(float), handle_a);
            id<MTLBuffer> buf_b = get_or_create_buffer(dev, b, K * N * sizeof(float), handle_b);
            id<MTLBuffer> buf_out = get_or_create_buffer(dev, out, M * N * sizeof(float), handle_out);

            MPSMatrixDescriptor* desc_a = [MPSMatrixDescriptor matrixDescriptorWithRows:M
                                                                                columns:K
                                                                               rowBytes:K * sizeof(float)
                                                                               dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor* desc_b = [MPSMatrixDescriptor matrixDescriptorWithRows:K
                                                                                columns:N
                                                                               rowBytes:N * sizeof(float)
                                                                               dataType:MPSDataTypeFloat32];
            MPSMatrixDescriptor* desc_out = [MPSMatrixDescriptor matrixDescriptorWithRows:M
                                                                                  columns:N
                                                                                 rowBytes:N * sizeof(float)
                                                                                 dataType:MPSDataTypeFloat32];

            MPSMatrix* mat_a = [[MPSMatrix alloc] initWithBuffer:buf_a descriptor:desc_a];
            MPSMatrix* mat_b = [[MPSMatrix alloc] initWithBuffer:buf_b descriptor:desc_b];
            MPSMatrix* mat_out = [[MPSMatrix alloc] initWithBuffer:buf_out descriptor:desc_out];

            MPSMatrixMultiplication* mps_gemm = [[MPSMatrixMultiplication alloc] initWithDevice:dev
                                                                                  transposeLeft:NO
                                                                                 transposeRight:NO
                                                                                     resultRows:M
                                                                                  resultColumns:N
                                                                                interiorColumns:K
                                                                                          alpha:1.0
                                                                                           beta:0.0];

            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            [mps_gemm encodeToCommandBuffer:cmd leftMatrix:mat_a rightMatrix:mat_b resultMatrix:mat_out];
            [cmd commit];
            [cmd waitUntilCompleted];

            if (!handle_out && out != [buf_out contents]) {
                std::memcpy(out, [buf_out contents], M * N * sizeof(float));
            }
            return;
        }
#endif

        // Tiled Metal compute shader fallback
        id<MTLComputePipelineState> pipeline = ctx.get_pipeline("gemm_tiled_float");
        if (!pipeline) return;

        id<MTLBuffer> buf_a = get_or_create_buffer(dev, a, M * K * sizeof(float), handle_a);
        id<MTLBuffer> buf_b = get_or_create_buffer(dev, b, K * N * sizeof(float), handle_b);
        id<MTLBuffer> buf_out = get_or_create_buffer(dev, out, M * N * sizeof(float), handle_out);

        uint32_t m_u32 = static_cast<uint32_t>(M);
        uint32_t k_u32 = static_cast<uint32_t>(K);
        uint32_t n_u32 = static_cast<uint32_t>(N);

        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

        [enc setComputePipelineState:pipeline];
        [enc setBuffer:buf_a offset:0 atIndex:0];
        [enc setBuffer:buf_b offset:0 atIndex:1];
        [enc setBuffer:buf_out offset:0 atIndex:2];
        [enc setBytes:&m_u32 length:sizeof(uint32_t) atIndex:3];
        [enc setBytes:&k_u32 length:sizeof(uint32_t) atIndex:4];
        [enc setBytes:&n_u32 length:sizeof(uint32_t) atIndex:5];

        MTLSize groupSize = MTLSizeMake(16, 16, 1);
        MTLSize gridSize = MTLSizeMake((N + 15) / 16 * 16, (M + 15) / 16 * 16, 1);

        [enc dispatchThreads:gridSize threadsPerThreadgroup:groupSize];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        if (!handle_out && out != [buf_out contents]) {
            std::memcpy(out, [buf_out contents], M * N * sizeof(float));
        }
    }
}

} // namespace metal
} // namespace openkl
