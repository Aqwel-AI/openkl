#include <metal_stdlib>
using namespace metal;

// 1. Parallel reduction: Sum Float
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

// 2. Parallel reduction: Sum Int32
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

// 3. Element-wise Add: a + b
kernel void add_float(device const float* a [[buffer(0)]],
                      device const float* b [[buffer(1)]],
                      device float* out [[buffer(2)]],
                      constant uint& n [[buffer(3)]],
                      uint id [[thread_position_in_grid]]) {
    if (id < n) {
        out[id] = a[id] + b[id];
    }
}

// 4. Element-wise Add Scalar: a + scalar
kernel void add_scalar_float(device const float* a [[buffer(0)]],
                             constant float& s [[buffer(1)]],
                             device float* out [[buffer(2)]],
                             constant uint& n [[buffer(3)]],
                             uint id [[thread_position_in_grid]]) {
    if (id < n) {
        out[id] = a[id] + s;
    }
}

// 5. Comparison: a > threshold
kernel void greater_than_float(device const float* a [[buffer(0)]],
                               constant float& threshold [[buffer(1)]],
                               device uchar* out [[buffer(2)]],
                               constant uint& n [[buffer(3)]],
                               uint id [[thread_position_in_grid]]) {
    if (id < n) {
        out[id] = (a[id] > threshold) ? 1 : 0;
    }
}
