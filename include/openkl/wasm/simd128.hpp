#pragma once

#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <vector>
#include <string>
#include <memory>
#include <cstring>

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace openkl {
namespace wasm {

// 16-byte memory alignment utilities for WebAssembly SIMD128
inline bool is_simd128_aligned(const void* ptr) noexcept {
    return (reinterpret_cast<uintptr_t>(ptr) % 16) == 0;
}

inline void* simd128_aligned_alloc(size_t size) noexcept {
#if defined(_MSC_VER)
    return _aligned_malloc(size, 16);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 16, size) != 0) {
        return nullptr;
    }
    return ptr;
#endif
}

inline void simd128_aligned_free(void* ptr) noexcept {
#if defined(_MSC_VER)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

// 128-bit Vector Union Abstractions (Float32x4, Float64x2, Int32x4)
struct alignas(16) v128_f32x4 {
    union {
        float f[4];
#if defined(__wasm_simd128__)
        v128_t v;
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
        float32x4_t neon;
#elif defined(__SSE__)
        __m128 sse;
#endif
    };

    v128_f32x4() noexcept {
        f[0] = 0.0f; f[1] = 0.0f; f[2] = 0.0f; f[3] = 0.0f;
    }

    v128_f32x4(float v0, float v1, float v2, float v3) noexcept {
        f[0] = v0; f[1] = v1; f[2] = v2; f[3] = v3;
    }

    explicit v128_f32x4(float val) noexcept {
        f[0] = val; f[1] = val; f[2] = val; f[3] = val;
    }

    static v128_f32x4 load_aligned(const float* ptr) noexcept {
        v128_f32x4 res;
#if defined(__wasm_simd128__)
        res.v = wasm_v128_load(ptr);
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
        res.neon = vld1q_f32(ptr);
#elif defined(__SSE__)
        res.sse = _mm_load_ps(ptr);
#else
        std::memcpy(res.f, ptr, 16);
#endif
        return res;
    }

    static v128_f32x4 load_unaligned(const float* ptr) noexcept {
        v128_f32x4 res;
#if defined(__wasm_simd128__)
        res.v = wasm_v128_load(ptr);
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
        res.neon = vld1q_f32(ptr);
#elif defined(__SSE__)
        res.sse = _mm_loadu_ps(ptr);
#else
        std::memcpy(res.f, ptr, 16);
#endif
        return res;
    }

    void store_aligned(float* ptr) const noexcept {
#if defined(__wasm_simd128__)
        wasm_v128_store(ptr, v);
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
        vst1q_f32(ptr, neon);
#elif defined(__SSE__)
        _mm_store_ps(ptr, sse);
#else
        std::memcpy(ptr, f, 16);
#endif
    }

    void store_unaligned(float* ptr) const noexcept {
#if defined(__wasm_simd128__)
        wasm_v128_store(ptr, v);
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
        vst1q_f32(ptr, neon);
#elif defined(__SSE__)
        _mm_storeu_ps(ptr, sse);
#else
        std::memcpy(ptr, f, 16);
#endif
    }
};

struct alignas(16) v128_f64x2 {
    union {
        double d[2];
#if defined(__wasm_simd128__)
        v128_t v;
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
        float64x2_t neon;
#elif defined(__SSE2__)
        __m128d sse;
#endif
    };

    v128_f64x2() noexcept {
        d[0] = 0.0; d[1] = 0.0;
    }

    v128_f64x2(double v0, double v1) noexcept {
        d[0] = v0; d[1] = v1;
    }

    explicit v128_f64x2(double val) noexcept {
        d[0] = val; d[1] = val;
    }

    static v128_f64x2 load_aligned(const double* ptr) noexcept {
        v128_f64x2 res;
#if defined(__wasm_simd128__)
        res.v = wasm_v128_load(ptr);
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
        res.neon = vld1q_f64(ptr);
#elif defined(__SSE2__)
        res.sse = _mm_load_pd(ptr);
#else
        std::memcpy(res.d, ptr, 16);
#endif
        return res;
    }

    void store_aligned(double* ptr) const noexcept {
#if defined(__wasm_simd128__)
        wasm_v128_store(ptr, v);
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
        vst1q_f64(ptr, neon);
#elif defined(__SSE2__)
        _mm_store_pd(ptr, sse);
#else
        std::memcpy(ptr, d, 16);
#endif
    }
};

struct alignas(16) v128_i32x4 {
    union {
        int32_t i[4];
#if defined(__wasm_simd128__)
        v128_t v;
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
        int32x4_t neon;
#elif defined(__SSE2__)
        __m128i sse;
#endif
    };

    v128_i32x4() noexcept {
        i[0] = 0; i[1] = 0; i[2] = 0; i[3] = 0;
    }

    v128_i32x4(int32_t v0, int32_t v1, int32_t v2, int32_t v3) noexcept {
        i[0] = v0; i[1] = v1; i[2] = v2; i[3] = v3;
    }

    explicit v128_i32x4(int32_t val) noexcept {
        i[0] = val; i[1] = val; i[2] = val; i[3] = val;
    }

    static v128_i32x4 load_aligned(const int32_t* ptr) noexcept {
        v128_i32x4 res;
#if defined(__wasm_simd128__)
        res.v = wasm_v128_load(ptr);
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
        res.neon = vld1q_s32(ptr);
#elif defined(__SSE2__)
        res.sse = _mm_load_si128(reinterpret_cast<const __m128i*>(ptr));
#else
        std::memcpy(res.i, ptr, 16);
#endif
        return res;
    }

    void store_aligned(int32_t* ptr) const noexcept {
#if defined(__wasm_simd128__)
        wasm_v128_store(ptr, v);
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
        vst1q_s32(ptr, neon);
#elif defined(__SSE2__)
        _mm_store_si128(reinterpret_cast<__m128i*>(ptr), sse);
#else
        std::memcpy(ptr, i, 16);
#endif
    }
};

// SIMD128 Vector Operations (f32x4)
inline v128_f32x4 simd128_f32x4_add(v128_f32x4 a, v128_f32x4 b) noexcept {
    v128_f32x4 r;
#if defined(__wasm_simd128__)
    r.v = wasm_f32x4_add(a.v, b.v);
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    r.neon = vaddq_f32(a.neon, b.neon);
#elif defined(__SSE__)
    r.sse = _mm_add_ps(a.sse, b.sse);
#else
    for (int k = 0; k < 4; ++k) r.f[k] = a.f[k] + b.f[k];
#endif
    return r;
}

inline v128_f32x4 simd128_f32x4_sub(v128_f32x4 a, v128_f32x4 b) noexcept {
    v128_f32x4 r;
#if defined(__wasm_simd128__)
    r.v = wasm_f32x4_sub(a.v, b.v);
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    r.neon = vsubq_f32(a.neon, b.neon);
#elif defined(__SSE__)
    r.sse = _mm_sub_ps(a.sse, b.sse);
#else
    for (int k = 0; k < 4; ++k) r.f[k] = a.f[k] - b.f[k];
#endif
    return r;
}

inline v128_f32x4 simd128_f32x4_mul(v128_f32x4 a, v128_f32x4 b) noexcept {
    v128_f32x4 r;
#if defined(__wasm_simd128__)
    r.v = wasm_f32x4_mul(a.v, b.v);
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    r.neon = vmulq_f32(a.neon, b.neon);
#elif defined(__SSE__)
    r.sse = _mm_mul_ps(a.sse, b.sse);
#else
    for (int k = 0; k < 4; ++k) r.f[k] = a.f[k] * b.f[k];
#endif
    return r;
}

inline v128_f32x4 simd128_f32x4_div(v128_f32x4 a, v128_f32x4 b) noexcept {
    v128_f32x4 r;
#if defined(__wasm_simd128__)
    r.v = wasm_f32x4_div(a.v, b.v);
#elif defined(__ARM_NEON) || defined(__ARM_NEON__) && defined(__aarch64__)
    r.neon = vdivq_f32(a.neon, b.neon);
#elif defined(__SSE__)
    r.sse = _mm_div_ps(a.sse, b.sse);
#else
    for (int k = 0; k < 4; ++k) r.f[k] = a.f[k] / b.f[k];
#endif
    return r;
}

inline v128_f32x4 simd128_f32x4_fma(v128_f32x4 a, v128_f32x4 b, v128_f32x4 c) noexcept {
    v128_f32x4 r;
#if defined(__wasm_simd128__)
    r.v = wasm_f32x4_relaxed_madd(a.v, b.v, c.v);
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    r.neon = vmlaq_f32(c.neon, a.neon, b.neon); // c + a * b
#elif defined(__FMA__)
    r.sse = _mm_fmadd_ps(a.sse, b.sse, c.sse);
#else
    for (int k = 0; k < 4; ++k) r.f[k] = a.f[k] * b.f[k] + c.f[k];
#endif
    return r;
}

inline v128_f32x4 simd128_f32x4_max(v128_f32x4 a, v128_f32x4 b) noexcept {
    v128_f32x4 r;
#if defined(__wasm_simd128__)
    r.v = wasm_f32x4_max(a.v, b.v);
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    r.neon = vmaxq_f32(a.neon, b.neon);
#elif defined(__SSE__)
    r.sse = _mm_max_ps(a.sse, b.sse);
#else
    for (int k = 0; k < 4; ++k) r.f[k] = std::max(a.f[k], b.f[k]);
#endif
    return r;
}

inline v128_f32x4 simd128_f32x4_min(v128_f32x4 a, v128_f32x4 b) noexcept {
    v128_f32x4 r;
#if defined(__wasm_simd128__)
    r.v = wasm_f32x4_min(a.v, b.v);
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    r.neon = vminq_f32(a.neon, b.neon);
#elif defined(__SSE__)
    r.sse = _mm_min_ps(a.sse, b.sse);
#else
    for (int k = 0; k < 4; ++k) r.f[k] = std::min(a.f[k], b.f[k]);
#endif
    return r;
}

inline v128_f32x4 simd128_f32x4_sqrt(v128_f32x4 a) noexcept {
    v128_f32x4 r;
#if defined(__wasm_simd128__)
    r.v = wasm_f32x4_sqrt(a.v);
#elif defined(__ARM_NEON) || defined(__ARM_NEON__) && defined(__aarch64__)
    r.neon = vsqrtq_f32(a.neon);
#elif defined(__SSE__)
    r.sse = _mm_sqrt_ps(a.sse);
#else
    for (int k = 0; k < 4; ++k) r.f[k] = std::sqrt(a.f[k]);
#endif
    return r;
}

// High-Throughput Streaming SIMD128 Kernels (Phase 226)
void simd128_vector_add_f32(const float* a, const float* b, float* out, size_t n) noexcept;
void simd128_vector_sub_f32(const float* a, const float* b, float* out, size_t n) noexcept;
void simd128_vector_mul_f32(const float* a, const float* b, float* out, size_t n) noexcept;
void simd128_vector_div_f32(const float* a, const float* b, float* out, size_t n) noexcept;
void simd128_vector_fma_f32(const float* a, const float* b, const float* c, float* out, size_t n) noexcept;

// Horizontal Reductions
float simd128_reduce_sum_f32(const float* data, size_t n) noexcept;
double simd128_reduce_sum_f64(const double* data, size_t n) noexcept;
float simd128_reduce_dot_f32(const float* a, const float* b, size_t n) noexcept;
float simd128_reduce_min_f32(const float* data, size_t n) noexcept;
float simd128_reduce_max_f32(const float* data, size_t n) noexcept;

// Micro-Kernel Tiled SIMD128 GEMM for in-browser matrix multiplication
void simd128_gemm_f32(const float* A, const float* B, float* C,
                      size_t M, size_t N, size_t K,
                      float alpha = 1.0f, float beta = 0.0f) noexcept;

} // namespace wasm
} // namespace openkl
