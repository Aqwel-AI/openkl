#include <metal_stdlib>
using namespace metal;

// ==============================================================================
// 1. Parallel Reductions (Sum, Min, Max)
// ==============================================================================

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

// ==============================================================================
// 2. Binary & Scalar Arithmetic
// ==============================================================================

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

// ==============================================================================
// 3. Unary Math Functions
// ==============================================================================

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

// ==============================================================================
// 4. Comparisons (Scalar & Binary)
// ==============================================================================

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

// ==============================================================================
// 5. Compound Boolean & Bitwise (&, |, ~, ^)
// ==============================================================================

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

// ==============================================================================
// 6. Vector / AI Embeddings (Cosine Similarity, Dot Product, L2 Distance)
// ==============================================================================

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
