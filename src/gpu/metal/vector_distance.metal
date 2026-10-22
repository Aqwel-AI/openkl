#include <metal_stdlib>
using namespace metal;

// Phase 303: Fused Metal Distance Kernels for Vector Columns

kernel void metal_vector_cosine_similarity(
    device const float* vectors [[buffer(0)]],
    constant const float* query [[buffer(1)]],
    constant uint& dim [[buffer(2)]],
    constant uint& num_vectors [[buffer(3)]],
    constant float& query_norm [[buffer(4)]],
    device float* out_scores [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_vectors) return;

    device const float* vec = vectors + (gid * dim);
    float dot = 0.0f;
    float norm_sq = 0.0f;
    uint j = 0;

    for (; j + 3 < dim; j += 4) {
        float4 v = *reinterpret_cast<device const float4*>(vec + j);
        float4 q = *reinterpret_cast<constant const float4*>(query + j);
        dot += dot(v, q);
        norm_sq += dot(v, v);
    }
    for (; j < dim; ++j) {
        float v = vec[j];
        float q = query[j];
        dot += v * q;
        norm_sq += v * v;
    }

    float vec_norm = sqrt(norm_sq);
    float denom = query_norm * vec_norm;
    out_scores[gid] = (denom > 1e-12f) ? clamp(dot / denom, -1.0f, 1.0f) : 0.0f;
}

kernel void metal_vector_l2_distance(
    device const float* vectors [[buffer(0)]],
    constant const float* query [[buffer(1)]],
    constant uint& dim [[buffer(2)]],
    constant uint& num_vectors [[buffer(3)]],
    device float* out_scores [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_vectors) return;

    device const float* vec = vectors + (gid * dim);
    float dist_sq = 0.0f;
    uint j = 0;

    for (; j + 3 < dim; j += 4) {
        float4 v = *reinterpret_cast<device const float4*>(vec + j);
        float4 q = *reinterpret_cast<constant const float4*>(query + j);
        float4 diff = v - q;
        dist_sq += dot(diff, diff);
    }
    for (; j < dim; ++j) {
        float diff = vec[j] - query[j];
        dist_sq += diff * diff;
    }

    out_scores[gid] = sqrt(dist_sq);
}

kernel void metal_vector_dot_product(
    device const float* vectors [[buffer(0)]],
    constant const float* query [[buffer(1)]],
    constant uint& dim [[buffer(2)]],
    constant uint& num_vectors [[buffer(3)]],
    device float* out_scores [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= num_vectors) return;

    device const float* vec = vectors + (gid * dim);
    float dot_val = 0.0f;
    uint j = 0;

    for (; j + 3 < dim; j += 4) {
        float4 v = *reinterpret_cast<device const float4*>(vec + j);
        float4 q = *reinterpret_cast<constant const float4*>(query + j);
        dot_val += dot(v, q);
    }
    for (; j < dim; ++j) {
        dot_val += vec[j] * query[j];
    }

    out_scores[gid] = dot_val;
}
