#include "openkl/wasm/simd128.hpp"

namespace openkl {
namespace wasm {

void simd128_vector_add_f32(const float* a, const float* b, float* out, size_t n) noexcept {
    size_t i = 0;
    const size_t vec_limit = n >= 4 ? n - 3 : 0;
    for (; i < vec_limit; i += 4) {
        v128_f32x4 va = v128_f32x4::load_unaligned(a + i);
        v128_f32x4 vb = v128_f32x4::load_unaligned(b + i);
        v128_f32x4 vr = simd128_f32x4_add(va, vb);
        vr.store_unaligned(out + i);
    }
    for (; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}

void simd128_vector_sub_f32(const float* a, const float* b, float* out, size_t n) noexcept {
    size_t i = 0;
    const size_t vec_limit = n >= 4 ? n - 3 : 0;
    for (; i < vec_limit; i += 4) {
        v128_f32x4 va = v128_f32x4::load_unaligned(a + i);
        v128_f32x4 vb = v128_f32x4::load_unaligned(b + i);
        v128_f32x4 vr = simd128_f32x4_sub(va, vb);
        vr.store_unaligned(out + i);
    }
    for (; i < n; ++i) {
        out[i] = a[i] - b[i];
    }
}

void simd128_vector_mul_f32(const float* a, const float* b, float* out, size_t n) noexcept {
    size_t i = 0;
    const size_t vec_limit = n >= 4 ? n - 3 : 0;
    for (; i < vec_limit; i += 4) {
        v128_f32x4 va = v128_f32x4::load_unaligned(a + i);
        v128_f32x4 vb = v128_f32x4::load_unaligned(b + i);
        v128_f32x4 vr = simd128_f32x4_mul(va, vb);
        vr.store_unaligned(out + i);
    }
    for (; i < n; ++i) {
        out[i] = a[i] * b[i];
    }
}

void simd128_vector_div_f32(const float* a, const float* b, float* out, size_t n) noexcept {
    size_t i = 0;
    const size_t vec_limit = n >= 4 ? n - 3 : 0;
    for (; i < vec_limit; i += 4) {
        v128_f32x4 va = v128_f32x4::load_unaligned(a + i);
        v128_f32x4 vb = v128_f32x4::load_unaligned(b + i);
        v128_f32x4 vr = simd128_f32x4_div(va, vb);
        vr.store_unaligned(out + i);
    }
    for (; i < n; ++i) {
        out[i] = a[i] / b[i];
    }
}

void simd128_vector_fma_f32(const float* a, const float* b, const float* c, float* out, size_t n) noexcept {
    size_t i = 0;
    const size_t vec_limit = n >= 4 ? n - 3 : 0;
    for (; i < vec_limit; i += 4) {
        v128_f32x4 va = v128_f32x4::load_unaligned(a + i);
        v128_f32x4 vb = v128_f32x4::load_unaligned(b + i);
        v128_f32x4 vc = v128_f32x4::load_unaligned(c + i);
        v128_f32x4 vr = simd128_f32x4_fma(va, vb, vc);
        vr.store_unaligned(out + i);
    }
    for (; i < n; ++i) {
        out[i] = a[i] * b[i] + c[i];
    }
}

float simd128_reduce_sum_f32(const float* data, size_t n) noexcept {
    if (n == 0) return 0.0f;
    v128_f32x4 acc(0.0f);
    size_t i = 0;
    const size_t vec_limit = n >= 4 ? n - 3 : 0;
    for (; i < vec_limit; i += 4) {
        v128_f32x4 v = v128_f32x4::load_unaligned(data + i);
        acc = simd128_f32x4_add(acc, v);
    }
    float total = acc.f[0] + acc.f[1] + acc.f[2] + acc.f[3];
    for (; i < n; ++i) {
        total += data[i];
    }
    return total;
}

double simd128_reduce_sum_f64(const double* data, size_t n) noexcept {
    if (n == 0) return 0.0;
    double total = 0.0;
    size_t i = 0;
    for (; i < n; ++i) {
        total += data[i];
    }
    return total;
}

float simd128_reduce_dot_f32(const float* a, const float* b, size_t n) noexcept {
    if (n == 0) return 0.0f;
    v128_f32x4 acc(0.0f);
    size_t i = 0;
    const size_t vec_limit = n >= 4 ? n - 3 : 0;
    for (; i < vec_limit; i += 4) {
        v128_f32x4 va = v128_f32x4::load_unaligned(a + i);
        v128_f32x4 vb = v128_f32x4::load_unaligned(b + i);
        acc = simd128_f32x4_fma(va, vb, acc);
    }
    float total = acc.f[0] + acc.f[1] + acc.f[2] + acc.f[3];
    for (; i < n; ++i) {
        total += a[i] * b[i];
    }
    return total;
}

float simd128_reduce_min_f32(const float* data, size_t n) noexcept {
    if (n == 0) return 0.0f;
    v128_f32x4 acc(data[0]);
    size_t i = 0;
    const size_t vec_limit = n >= 4 ? n - 3 : 0;
    for (; i < vec_limit; i += 4) {
        v128_f32x4 v = v128_f32x4::load_unaligned(data + i);
        acc = simd128_f32x4_min(acc, v);
    }
    float m = std::min({acc.f[0], acc.f[1], acc.f[2], acc.f[3]});
    for (; i < n; ++i) {
        m = std::min(m, data[i]);
    }
    return m;
}

float simd128_reduce_max_f32(const float* data, size_t n) noexcept {
    if (n == 0) return 0.0f;
    v128_f32x4 acc(data[0]);
    size_t i = 0;
    const size_t vec_limit = n >= 4 ? n - 3 : 0;
    for (; i < vec_limit; i += 4) {
        v128_f32x4 v = v128_f32x4::load_unaligned(data + i);
        acc = simd128_f32x4_max(acc, v);
    }
    float m = std::max({acc.f[0], acc.f[1], acc.f[2], acc.f[3]});
    for (; i < n; ++i) {
        m = std::max(m, data[i]);
    }
    return m;
}

void simd128_gemm_f32(const float* A, const float* B, float* C,
                      size_t M, size_t N, size_t K,
                      float alpha, float beta) noexcept {
    // Standard row-major GEMM: C = alpha * (A @ B) + beta * C
    // Uses 128-bit vector blocking along N
    const size_t vec_N = N >= 4 ? N - 3 : 0;

    for (size_t i = 0; i < M; ++i) {
        const float* a_row = A + i * K;
        float* c_row = C + i * N;

        // Apply beta scaling to C
        if (beta == 0.0f) {
            std::memset(c_row, 0, N * sizeof(float));
        } else if (beta != 1.0f) {
            for (size_t j = 0; j < N; ++j) {
                c_row[j] *= beta;
            }
        }

        for (size_t k = 0; k < K; ++k) {
            const float a_val = alpha * a_row[k];
            if (a_val == 0.0f) continue;

            const v128_f32x4 a_vec(a_val);
            const float* b_row = B + k * N;

            size_t j = 0;
            for (; j < vec_N; j += 4) {
                v128_f32x4 b_vec = v128_f32x4::load_unaligned(b_row + j);
                v128_f32x4 c_vec = v128_f32x4::load_unaligned(c_row + j);
                v128_f32x4 updated = simd128_f32x4_fma(a_vec, b_vec, c_vec);
                updated.store_unaligned(c_row + j);
            }
            for (; j < N; ++j) {
                c_row[j] += a_val * b_row[j];
            }
        }
    }
}

} // namespace wasm
} // namespace openkl
