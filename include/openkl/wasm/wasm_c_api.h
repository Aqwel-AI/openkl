#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#define OPENKL_WASM_EXPORT EMSCRIPTEN_KEEPALIVE
#else
#define OPENKL_WASM_EXPORT
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Memory Management
OPENKL_WASM_EXPORT void* openkl_wasm_alloc(size_t size);
OPENKL_WASM_EXPORT void openkl_wasm_free_mem(void* ptr);

// SIMD128 Vectorized Vector Arithmetic (Phase 226)
OPENKL_WASM_EXPORT void openkl_wasm_simd_add_f32(const float* a, const float* b, float* out, size_t n);
OPENKL_WASM_EXPORT void openkl_wasm_simd_sub_f32(const float* a, const float* b, float* out, size_t n);
OPENKL_WASM_EXPORT void openkl_wasm_simd_mul_f32(const float* a, const float* b, float* out, size_t n);
OPENKL_WASM_EXPORT void openkl_wasm_simd_div_f32(const float* a, const float* b, float* out, size_t n);
OPENKL_WASM_EXPORT void openkl_wasm_simd_fma_f32(const float* a, const float* b, const float* c, float* out, size_t n);

// SIMD128 Reductions
OPENKL_WASM_EXPORT float openkl_wasm_simd_sum_f32(const float* data, size_t n);
OPENKL_WASM_EXPORT float openkl_wasm_simd_dot_f32(const float* a, const float* b, size_t n);
OPENKL_WASM_EXPORT float openkl_wasm_simd_min_f32(const float* data, size_t n);
OPENKL_WASM_EXPORT float openkl_wasm_simd_max_f32(const float* data, size_t n);

// SIMD128 Tiled GEMM
OPENKL_WASM_EXPORT void openkl_wasm_simd_gemm_f32(const float* A, const float* B, float* C,
                                                 size_t M, size_t N, size_t K,
                                                 float alpha, float beta);

// WebGPU WGSL Shaders Accessors (Phase 227)
OPENKL_WASM_EXPORT const char* openkl_wasm_get_wgsl_gemm(size_t tile_size);
OPENKL_WASM_EXPORT const char* openkl_wasm_get_wgsl_elementwise(const char* op);
OPENKL_WASM_EXPORT const char* openkl_wasm_get_wgsl_reduction(const char* op);

#ifdef __cplusplus
}
#endif
