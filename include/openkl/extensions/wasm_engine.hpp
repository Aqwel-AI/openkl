#pragma once

#include "openkl/core/table.hpp"
#include <string>
#include <vector>
#include <memory>

namespace openkl {
namespace wasm {

class WebGPUShaderGenerator {
public:
    static std::string generate_vector_add_wgsl();
    static std::string generate_reduction_sum_wgsl();
    static std::string generate_predicate_filter_wgsl();
};

class WasmQueryEngine {
public:
    WasmQueryEngine() = default;
    ~WasmQueryEngine() = default;

    // Emulated / exported Wasm query executor
    static std::string execute_wasm_sql(const std::string& sql, const Table& table);
};

// C ABI for WebAssembly runtime bindings
extern "C" {
    void* openkl_wasm_malloc(size_t size);
    void openkl_wasm_free(void* ptr);
    int openkl_wasm_run_query(const char* query, const void* table_bytes, size_t len, char* out_buf, size_t out_max);
}

} // namespace wasm
} // namespace openkl
