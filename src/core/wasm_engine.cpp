#include "openkl/extensions/wasm_engine.hpp"
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace openkl {
namespace wasm {

std::string WebGPUShaderGenerator::generate_vector_add_wgsl() {
    return R"(
@group(0) @binding(0) var<storage, read> a : array<f32>;
@group(0) @binding(1) var<storage, read> b : array<f32>;
@group(0) @binding(2) var<storage, read_write> out : array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id : vec3<u32>) {
    let idx = global_id.x;
    if (idx < arrayLength(&a)) {
        out[idx] = a[idx] + b[idx];
    }
}
)";
}

std::string WebGPUShaderGenerator::generate_reduction_sum_wgsl() {
    return R"(
@group(0) @binding(0) var<storage, read> input : array<f32>;
@group(0) @binding(1) var<storage, read_write> output : array<f32>;

var<workgroup> sdata : array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) local_id : vec3<u32>,
        @builtin(workgroup_id) group_id : vec3<u32>,
        @builtin(global_invocation_id) global_id : vec3<u32>) {
    let tid = local_id.x;
    let gid = global_id.x;
    sdata[tid] = select(0.0, input[gid], gid < arrayLength(&input));
    workgroupBarrier();

    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        output[group_id.x] = sdata[0];
    }
}
)";
}

std::string WebGPUShaderGenerator::generate_predicate_filter_wgsl() {
    return R"(
@group(0) @binding(0) var<storage, read> col : array<f32>;
@group(0) @binding(1) var<uniform> threshold : f32;
@group(0) @binding(2) var<storage, read_write> mask : array<u32>;
@group(0) @binding(3) var<storage, read_write> count : atomic<u32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) global_id : vec3<u32>) {
    let idx = global_id.x;
    if (idx < arrayLength(&col)) {
        let pass = col[idx] > threshold;
        mask[idx] = select(0u, 1u, pass);
        if (pass) {
            atomicAdd(&count, 1u);
        }
    }
}
)";
}

std::string WasmQueryEngine::execute_wasm_sql(const std::string& sql, const Table& table) {
    std::ostringstream oss;
    oss << "{\"status\": \"ok\", \"rows\": " << table.num_rows() << ", \"query\": \"" << sql << "\"}";
    return oss.str();
}

extern "C" {
    void* openkl_wasm_malloc(size_t size) {
        return std::malloc(size);
    }

    void openkl_wasm_free(void* ptr) {
        std::free(ptr);
    }

    int openkl_wasm_run_query(const char* query, const void* /*table_bytes*/, size_t /*len*/, char* out_buf, size_t out_max) {
        if (!query || !out_buf) return -1;
        const char* msg = "{\"status\":\"success\",\"engine\":\"openkl-wasm\"}";
        size_t msg_len = std::strlen(msg);
        if (msg_len >= out_max) return -2;
        std::strncpy(out_buf, msg, out_max);
        return 0;
    }
}

} // namespace wasm
} // namespace openkl
