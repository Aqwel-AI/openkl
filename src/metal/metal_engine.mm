#import "metal_engine.h"
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <iostream>

namespace openkl {
namespace metal {

static const char* METAL_SOURCE = R"MSL(
#include <metal_stdlib>
using namespace metal;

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

kernel void add_float(device const float* a [[buffer(0)]],
                      device const float* b [[buffer(1)]],
                      device float* out [[buffer(2)]],
                      constant uint& n [[buffer(3)]],
                      uint id [[thread_position_in_grid]]) {
    if (id < n) {
        out[id] = a[id] + b[id];
    }
}

kernel void add_scalar_float(device const float* a [[buffer(0)]],
                             constant float& s [[buffer(1)]],
                             device float* out [[buffer(2)]],
                             constant uint& n [[buffer(3)]],
                             uint id [[thread_position_in_grid]]) {
    if (id < n) {
        out[id] = a[id] + s;
    }
}

kernel void greater_than_float(device const float* a [[buffer(0)]],
                               constant float& threshold [[buffer(1)]],
                               device uchar* out [[buffer(2)]],
                               constant uint& n [[buffer(3)]],
                               uint id [[thread_position_in_grid]]) {
    if (id < n) {
        out[id] = (a[id] > threshold) ? 1 : 0;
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

private:
    MetalContext() {
        @autoreleasepool {
            device_ = MTLCreateSystemDefaultDevice();
            if (!device_) {
                return;
            }

            command_queue_ = [device_ newCommandQueue];
            if (!command_queue_) {
                return;
            }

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
    if (!is_available()) {
        return "None";
    }
    id<MTLDevice> dev = MetalContext::instance().device();
    return std::string([[dev name] UTF8String]);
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
        (void)buf; // released by ARC transfer
    }
}

static id<MTLBuffer> get_or_create_buffer(id<MTLDevice> dev, const void* data, size_t bytes, void* handle) {
    if (handle) {
        return (__bridge id<MTLBuffer>)handle;
    }
    return [dev newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
}

double sum_float(const void* data, size_t count, void* mtl_buf_handle) {
    if (count == 0) return 0.0;
    if (!is_available()) return 0.0;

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
        for (NSUInteger i = 0; i < num_groups; ++i) {
            total += partials[i];
        }
        return total;
    }
}

double sum_int32(const void* data, size_t count, void* mtl_buf_handle) {
    if (count == 0) return 0.0;
    if (!is_available()) return 0.0;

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
        for (NSUInteger i = 0; i < num_groups; ++i) {
            total += partials[i];
        }
        return static_cast<double>(total);
    }
}

double sum_double(const void* data, size_t count, void* mtl_buf_handle) {
    // Metal natively prefers single-precision floats; fallback cleanly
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

void add_float(const void* a, const void* b, void* out, size_t count,
               void* handle_a, void* handle_b, void* handle_out) {
    if (count == 0 || !is_available()) return;

    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        id<MTLDevice> dev = ctx.device();
        id<MTLComputePipelineState> pipeline = ctx.get_pipeline("add_float");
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

void add_scalar_float(const void* a, float scalar, void* out, size_t count,
                      void* handle_a, void* handle_out) {
    if (count == 0 || !is_available()) return;

    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        id<MTLDevice> dev = ctx.device();
        id<MTLComputePipelineState> pipeline = ctx.get_pipeline("add_scalar_float");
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

void greater_than_float(const void* a, float threshold, void* out_mask, size_t count,
                        void* handle_a, void* handle_out) {
    if (count == 0 || !is_available()) return;

    @autoreleasepool {
        auto& ctx = MetalContext::instance();
        id<MTLDevice> dev = ctx.device();
        id<MTLComputePipelineState> pipeline = ctx.get_pipeline("greater_than_float");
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

} // namespace metal
} // namespace openkl
