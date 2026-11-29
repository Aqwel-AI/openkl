#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include <cstddef>
#include <memory>

namespace openkl {
namespace wasm {

struct WGSLBindEntry {
    uint32_t binding;
    std::string name;
    std::string type;       // "storage", "uniform"
    std::string access;     // "read", "read_write"
};

struct WGSLPipelineDescriptor {
    std::string name;
    std::string shader_code;
    std::vector<WGSLBindEntry> bindings;
    uint32_t workgroup_size_x;
    uint32_t workgroup_size_y;
    uint32_t workgroup_size_z;
    uint32_t dispatch_x;
    uint32_t dispatch_y;
    uint32_t dispatch_z;
};

class WGSLShaderGenerator {
public:
    // Generate WebGPU compute shaders in WGSL
    static std::string generate_tiled_gemm_wgsl(size_t tile_size = 16);
    static std::string generate_elementwise_wgsl(const std::string& op);
    static std::string generate_reduction_wgsl(const std::string& op = "sum");

    // Compute pipeline reflection and dispatch layout calculation
    static WGSLPipelineDescriptor get_gemm_pipeline(size_t M, size_t N, size_t K, size_t tile_size = 16);
    static WGSLPipelineDescriptor get_elementwise_pipeline(size_t length, const std::string& op);
    static WGSLPipelineDescriptor get_reduction_pipeline(size_t length, const std::string& op = "sum");

    // Software simulator verifying exact bitwise/numerical behavior of WGSL shader logic
    static void simulate_gemm(const float* A, const float* B, float* C,
                              size_t M, size_t N, size_t K,
                              float alpha = 1.0f, float beta = 0.0f);
    static void simulate_elementwise(const float* A, const float* B, float* C,
                                    size_t N, const std::string& op);
    static float simulate_reduction(const float* input, size_t N, const std::string& op = "sum");
};

} // namespace wasm
} // namespace openkl
