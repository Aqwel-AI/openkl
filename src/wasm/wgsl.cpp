#include "openkl/wasm/wgsl.hpp"
#include <sstream>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <cstring>

namespace openkl {
namespace wasm {

std::string WGSLShaderGenerator::generate_tiled_gemm_wgsl(size_t tile_size) {
    std::ostringstream oss;
    oss << R"(// OpenKL Auto-Generated WebGPU WGSL Tiled GEMM Compute Shader
// Tile Size: )" << tile_size << R"(x)" << tile_size << R"(

struct Uniforms {
    M: u32,
    N: u32,
    K: u32,
    alpha: f32,
    beta: f32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;

var<workgroup> tileA: array<array<f32, )" << tile_size << R"(>, )" << tile_size << R"(>;
var<workgroup> tileB: array<array<f32, )" << tile_size << R"(>, )" << tile_size << R"(>;

@compute @workgroup_size()" << tile_size << R"(, )" << tile_size << R"(, 1)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>
) {
    let row = global_id.y;
    let col = global_id.x;
    var acc: f32 = 0.0;

    let tileSize: u32 = )" << tile_size << R"(u;
    let numTiles: u32 = (uniforms.K + tileSize - 1u) / tileSize;

    for (var t: u32 = 0u; t < numTiles; t = t + 1u) {
        let a_col = t * tileSize + local_id.x;
        let b_row = t * tileSize + local_id.y;

        if (row < uniforms.M && a_col < uniforms.K) {
            tileA[local_id.y][local_id.x] = A[row * uniforms.K + a_col];
        } else {
            tileA[local_id.y][local_id.x] = 0.0;
        }

        if (b_row < uniforms.K && col < uniforms.N) {
            tileB[local_id.y][local_id.x] = B[b_row * uniforms.N + col];
        } else {
            tileB[local_id.y][local_id.x] = 0.0;
        }

        workgroupBarrier();

        for (var k: u32 = 0u; k < tileSize; k = k + 1u) {
            acc = acc + tileA[local_id.y][k] * tileB[k][local_id.x];
        }

        workgroupBarrier();
    }

    if (row < uniforms.M && col < uniforms.N) {
        let idx = row * uniforms.N + col;
        var prev: f32 = 0.0;
        if (uniforms.beta != 0.0) {
            prev = C[idx];
        }
        C[idx] = uniforms.alpha * acc + uniforms.beta * prev;
    }
}
)";
    return oss.str();
}

std::string WGSLShaderGenerator::generate_elementwise_wgsl(const std::string& op) {
    std::ostringstream oss;
    oss << R"(// OpenKL Auto-Generated WebGPU WGSL Elementwise Compute Shader
// Operation: )" << op << R"(

struct Uniforms {
    length: u32,
    param0: f32,
    param1: f32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> A: array<f32>;
)";

    bool is_binary = (op == "add" || op == "sub" || op == "mul" || op == "div" || op == "fma");

    if (is_binary) {
        oss << "@group(0) @binding(2) var<storage, read> B: array<f32>;\n";
        if (op == "fma") {
            oss << "@group(0) @binding(3) var<storage, read> C: array<f32>;\n";
            oss << "@group(0) @binding(4) var<storage, read_write> out: array<f32>;\n";
        } else {
            oss << "@group(0) @binding(3) var<storage, read_write> out: array<f32>;\n";
        }
    } else {
        oss << "@group(0) @binding(2) var<storage, read_write> out: array<f32>;\n";
    }

    oss << R"(
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let idx = global_id.x;
    if (idx >= uniforms.length) {
        return;
    }
)";

    if (op == "add") {
        oss << "    out[idx] = A[idx] + B[idx];\n";
    } else if (op == "sub") {
        oss << "    out[idx] = A[idx] - B[idx];\n";
    } else if (op == "mul") {
        oss << "    out[idx] = A[idx] * B[idx];\n";
    } else if (op == "div") {
        oss << "    out[idx] = A[idx] / B[idx];\n";
    } else if (op == "fma") {
        oss << "    out[idx] = A[idx] * B[idx] + C[idx];\n";
    } else if (op == "relu") {
        oss << "    out[idx] = max(0.0, A[idx]);\n";
    } else if (op == "gelu") {
        // 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        oss << "    let x = A[idx];\n";
        oss << "    let c = 0.7978845608 * (x + 0.044715 * x * x * x);\n";
        oss << "    out[idx] = 0.5 * x * (1.0 + tanh(c));\n";
    } else if (op == "silu") {
        oss << "    let x = A[idx];\n";
        oss << "    out[idx] = x / (1.0 + exp(-x));\n";
    } else if (op == "sigmoid") {
        oss << "    out[idx] = 1.0 / (1.0 + exp(-A[idx]));\n";
    } else if (op == "tanh") {
        oss << "    out[idx] = tanh(A[idx]);\n";
    } else if (op == "exp") {
        oss << "    out[idx] = exp(A[idx]);\n";
    } else if (op == "log") {
        oss << "    out[idx] = log(A[idx]);\n";
    } else if (op == "sqrt") {
        oss << "    out[idx] = sqrt(A[idx]);\n";
    } else if (op == "neg") {
        oss << "    out[idx] = -A[idx];\n";
    } else if (op == "scale_bias") {
        oss << "    out[idx] = A[idx] * uniforms.param0 + uniforms.param1;\n";
    } else {
        oss << "    out[idx] = A[idx];\n";
    }

    oss << "}\n";
    return oss.str();
}

std::string WGSLShaderGenerator::generate_reduction_wgsl(const std::string& op) {
    std::ostringstream oss;
    oss << R"(// OpenKL Auto-Generated WebGPU WGSL Tree Reduction Compute Shader
// Operation: )" << op << R"(

struct Uniforms {
    length: u32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;

var<workgroup> sdata: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(global_invocation_id) global_id: vec3<u32>
) {
    let tid = local_id.x;
    let gid = global_id.x;
)";

    if (op == "sum" || op == "mean") {
        oss << "    var val: f32 = 0.0;\n";
        oss << "    if (gid < uniforms.length) { val = input[gid]; }\n";
        oss << "    sdata[tid] = val;\n";
    } else if (op == "min") {
        oss << "    var val: f32 = 1e38;\n";
        oss << "    if (gid < uniforms.length) { val = input[gid]; }\n";
        oss << "    sdata[tid] = val;\n";
    } else if (op == "max") {
        oss << "    var val: f32 = -1e38;\n";
        oss << "    if (gid < uniforms.length) { val = input[gid]; }\n";
        oss << "    sdata[tid] = val;\n";
    } else if (op == "norm2") {
        oss << "    var val: f32 = 0.0;\n";
        oss << "    if (gid < uniforms.length) { let x = input[gid]; val = x * x; }\n";
        oss << "    sdata[tid] = val;\n";
    } else {
        oss << "    var val: f32 = 0.0;\n";
        oss << "    if (gid < uniforms.length) { val = input[gid]; }\n";
        oss << "    sdata[tid] = val;\n";
    }

    oss << R"(    workgroupBarrier();

    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (tid < s) {
)";
    if (op == "min") {
        oss << "            sdata[tid] = min(sdata[tid], sdata[tid + s]);\n";
    } else if (op == "max") {
        oss << "            sdata[tid] = max(sdata[tid], sdata[tid + s]);\n";
    } else {
        oss << "            sdata[tid] = sdata[tid] + sdata[tid + s];\n";
    }
    oss << R"(        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        output[group_id.x] = sdata[0];
    }
}
)";
    return oss.str();
}

WGSLPipelineDescriptor WGSLShaderGenerator::get_gemm_pipeline(size_t M, size_t N, size_t K, size_t tile_size) {
    (void)K;
    WGSLPipelineDescriptor desc;
    desc.name = "webgpu_tiled_gemm_" + std::to_string(tile_size) + "x" + std::to_string(tile_size);
    desc.shader_code = generate_tiled_gemm_wgsl(tile_size);
    desc.bindings = {
        {0, "uniforms", "uniform", "read"},
        {1, "A", "storage", "read"},
        {2, "B", "storage", "read"},
        {3, "C", "storage", "read_write"}
    };
    desc.workgroup_size_x = static_cast<uint32_t>(tile_size);
    desc.workgroup_size_y = static_cast<uint32_t>(tile_size);
    desc.workgroup_size_z = 1;
    desc.dispatch_x = static_cast<uint32_t>((N + tile_size - 1) / tile_size);
    desc.dispatch_y = static_cast<uint32_t>((M + tile_size - 1) / tile_size);
    desc.dispatch_z = 1;
    return desc;
}

WGSLPipelineDescriptor WGSLShaderGenerator::get_elementwise_pipeline(size_t length, const std::string& op) {
    WGSLPipelineDescriptor desc;
    desc.name = "webgpu_elementwise_" + op;
    desc.shader_code = generate_elementwise_wgsl(op);
    bool is_binary = (op == "add" || op == "sub" || op == "mul" || op == "div" || op == "fma");
    if (op == "fma") {
        desc.bindings = {
            {0, "uniforms", "uniform", "read"},
            {1, "A", "storage", "read"},
            {2, "B", "storage", "read"},
            {3, "C", "storage", "read"},
            {4, "out", "storage", "read_write"}
        };
    } else if (is_binary) {
        desc.bindings = {
            {0, "uniforms", "uniform", "read"},
            {1, "A", "storage", "read"},
            {2, "B", "storage", "read"},
            {3, "out", "storage", "read_write"}
        };
    } else {
        desc.bindings = {
            {0, "uniforms", "uniform", "read"},
            {1, "A", "storage", "read"},
            {2, "out", "storage", "read_write"}
        };
    }
    desc.workgroup_size_x = 64;
    desc.workgroup_size_y = 1;
    desc.workgroup_size_z = 1;
    desc.dispatch_x = static_cast<uint32_t>((length + 63) / 64);
    desc.dispatch_y = 1;
    desc.dispatch_z = 1;
    return desc;
}

WGSLPipelineDescriptor WGSLShaderGenerator::get_reduction_pipeline(size_t length, const std::string& op) {
    WGSLPipelineDescriptor desc;
    desc.name = "webgpu_reduction_" + op;
    desc.shader_code = generate_reduction_wgsl(op);
    desc.bindings = {
        {0, "uniforms", "uniform", "read"},
        {1, "input", "storage", "read"},
        {2, "output", "storage", "read_write"}
    };
    desc.workgroup_size_x = 64;
    desc.workgroup_size_y = 1;
    desc.workgroup_size_z = 1;
    desc.dispatch_x = static_cast<uint32_t>((length + 63) / 64);
    desc.dispatch_y = 1;
    desc.dispatch_z = 1;
    return desc;
}

void WGSLShaderGenerator::simulate_gemm(const float* A, const float* B, float* C,
                                       size_t M, size_t N, size_t K,
                                       float alpha, float beta) {
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            float acc = 0.0f;
            for (size_t k = 0; k < K; ++k) {
                acc += A[i * K + k] * B[k * N + j];
            }
            float prev = (beta != 0.0f) ? C[i * N + j] : 0.0f;
            C[i * N + j] = alpha * acc + beta * prev;
        }
    }
}

void WGSLShaderGenerator::simulate_elementwise(const float* A, const float* B, float* C,
                                             size_t N, const std::string& op) {
    if (op == "add") {
        for (size_t i = 0; i < N; ++i) C[i] = A[i] + B[i];
    } else if (op == "sub") {
        for (size_t i = 0; i < N; ++i) C[i] = A[i] - B[i];
    } else if (op == "mul") {
        for (size_t i = 0; i < N; ++i) C[i] = A[i] * B[i];
    } else if (op == "div") {
        for (size_t i = 0; i < N; ++i) C[i] = A[i] / B[i];
    } else if (op == "relu") {
        for (size_t i = 0; i < N; ++i) C[i] = std::max(0.0f, A[i]);
    } else if (op == "gelu") {
        for (size_t i = 0; i < N; ++i) {
            float x = A[i];
            float c = 0.7978845608f * (x + 0.044715f * x * x * x);
            C[i] = 0.5f * x * (1.0f + std::tanh(c));
        }
    } else if (op == "silu") {
        for (size_t i = 0; i < N; ++i) {
            float x = A[i];
            C[i] = x / (1.0f + std::exp(-x));
        }
    } else if (op == "sigmoid") {
        for (size_t i = 0; i < N; ++i) {
            C[i] = 1.0f / (1.0f + std::exp(-A[i]));
        }
    } else if (op == "tanh") {
        for (size_t i = 0; i < N; ++i) {
            C[i] = std::tanh(A[i]);
        }
    } else if (op == "exp") {
        for (size_t i = 0; i < N; ++i) {
            C[i] = std::exp(A[i]);
        }
    } else if (op == "log") {
        for (size_t i = 0; i < N; ++i) {
            C[i] = std::log(A[i]);
        }
    } else if (op == "sqrt") {
        for (size_t i = 0; i < N; ++i) {
            C[i] = std::sqrt(A[i]);
        }
    } else if (op == "neg") {
        for (size_t i = 0; i < N; ++i) {
            C[i] = -A[i];
        }
    } else {
        std::memcpy(C, A, N * sizeof(float));
    }
}

float WGSLShaderGenerator::simulate_reduction(const float* input, size_t N, const std::string& op) {
    if (N == 0) return 0.0f;
    if (op == "sum") {
        float sum = 0.0f;
        for (size_t i = 0; i < N; ++i) sum += input[i];
        return sum;
    } else if (op == "mean") {
        float sum = 0.0f;
        for (size_t i = 0; i < N; ++i) sum += input[i];
        return sum / static_cast<float>(N);
    } else if (op == "min") {
        float m = input[0];
        for (size_t i = 1; i < N; ++i) m = std::min(m, input[i]);
        return m;
    } else if (op == "max") {
        float m = input[0];
        for (size_t i = 1; i < N; ++i) m = std::max(m, input[i]);
        return m;
    } else if (op == "norm2") {
        float sum_sq = 0.0f;
        for (size_t i = 0; i < N; ++i) sum_sq += input[i] * input[i];
        return std::sqrt(sum_sq);
    }
    return 0.0f;
}

} // namespace wasm
} // namespace openkl
