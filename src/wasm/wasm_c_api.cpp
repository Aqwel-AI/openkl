#include "openkl/wasm/wasm_c_api.h"
#include "openkl/wasm/simd128.hpp"
#include "openkl/wasm/wgsl.hpp"
#include <string>
#include <cstdlib>

static std::string g_cached_gemm_wgsl;
static std::string g_cached_elem_wgsl;
static std::string g_cached_red_wgsl;

extern "C" {

void* openkl_wasm_alloc(size_t size) {
    return openkl::wasm::simd128_aligned_alloc(size);
}

void openkl_wasm_free_mem(void* ptr) {
    openkl::wasm::simd128_aligned_free(ptr);
}

void openkl_wasm_simd_add_f32(const float* a, const float* b, float* out, size_t n) {
    openkl::wasm::simd128_vector_add_f32(a, b, out, n);
}

void openkl_wasm_simd_sub_f32(const float* a, const float* b, float* out, size_t n) {
    openkl::wasm::simd128_vector_sub_f32(a, b, out, n);
}

void openkl_wasm_simd_mul_f32(const float* a, const float* b, float* out, size_t n) {
    openkl::wasm::simd128_vector_mul_f32(a, b, out, n);
}

void openkl_wasm_simd_div_f32(const float* a, const float* b, float* out, size_t n) {
    openkl::wasm::simd128_vector_div_f32(a, b, out, n);
}

void openkl_wasm_simd_fma_f32(const float* a, const float* b, const float* c, float* out, size_t n) {
    openkl::wasm::simd128_vector_fma_f32(a, b, c, out, n);
}

float openkl_wasm_simd_sum_f32(const float* data, size_t n) {
    return openkl::wasm::simd128_reduce_sum_f32(data, n);
}

float openkl_wasm_simd_dot_f32(const float* a, const float* b, size_t n) {
    return openkl::wasm::simd128_reduce_dot_f32(a, b, n);
}

float openkl_wasm_simd_min_f32(const float* data, size_t n) {
    return openkl::wasm::simd128_reduce_min_f32(data, n);
}

float openkl_wasm_simd_max_f32(const float* data, size_t n) {
    return openkl::wasm::simd128_reduce_max_f32(data, n);
}

void openkl_wasm_simd_gemm_f32(const float* A, const float* B, float* C,
                               size_t M, size_t N, size_t K,
                               float alpha, float beta) {
    openkl::wasm::simd128_gemm_f32(A, B, C, M, N, K, alpha, beta);
}

const char* openkl_wasm_get_wgsl_gemm(size_t tile_size) {
    g_cached_gemm_wgsl = openkl::wasm::WGSLShaderGenerator::generate_tiled_gemm_wgsl(tile_size);
    return g_cached_gemm_wgsl.c_str();
}

const char* openkl_wasm_get_wgsl_elementwise(const char* op) {
    if (!op) op = "add";
    g_cached_elem_wgsl = openkl::wasm::WGSLShaderGenerator::generate_elementwise_wgsl(op);
    return g_cached_elem_wgsl.c_str();
}

const char* openkl_wasm_get_wgsl_reduction(const char* op) {
    if (!op) op = "sum";
    g_cached_red_wgsl = openkl::wasm::WGSLShaderGenerator::generate_reduction_wgsl(op);
    return g_cached_red_wgsl.c_str();
}

}
