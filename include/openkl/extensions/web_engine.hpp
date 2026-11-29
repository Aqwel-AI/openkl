#pragma once

#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include "openkl/core/types.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include "openkl/compute/codegen.hpp"

namespace openkl {
namespace web {

// =============================================================================
// WebGPU Configuration & WGSL Shader Generator
// =============================================================================

enum class WGSLStorageAccess {
    ReadOnly,
    ReadWrite,
    Uniform
};

struct WebGPUBinding {
    uint32_t binding_index = 0;
    WGSLStorageAccess access = WGSLStorageAccess::ReadOnly;
    std::string var_name;
    std::string element_type = "f32";
    size_t byte_size = 0;
};

struct WebGPUWorkgroupSize {
    uint32_t x = 64;
    uint32_t y = 1;
    uint32_t z = 1;
};

struct WebGPUPipelineConfig {
    std::string label = "openkl_webgpu_pipeline";
    std::string entry_point = "main";
    WebGPUWorkgroupSize workgroup_size = {64, 1, 1};
    std::vector<WebGPUBinding> bindings;
    std::string wgsl_source;

    size_t calculate_workgroup_count(size_t total_elements) const {
        if (workgroup_size.x == 0) return 1;
        return (total_elements + workgroup_size.x - 1) / workgroup_size.x;
    }
};

class WGSLShaderGenerator {
public:
    // Generate fused WGSL compute shader from openkl::codegen::KernelSpec
    static std::string generate_fused_wgsl(const codegen::KernelSpec& spec, const WebGPUWorkgroupSize& wg_size = {64, 1, 1});

    // Generate high-speed vector arithmetic compute shader in WGSL
    static std::string generate_vector_arithmetic_wgsl(const std::string& op, size_t num_inputs = 2, const WebGPUWorkgroupSize& wg_size = {64, 1, 1});

    // Generate workgroup parallel reduction compute shader in WGSL (sum, min, max)
    static std::string generate_reduction_wgsl(const std::string& agg_op, const WebGPUWorkgroupSize& wg_size = {64, 1, 1});

    // Generate predicated filter-project compute shader in WGSL
    static std::string generate_filter_project_wgsl(
        const std::string& filter_expr,
        const std::vector<std::pair<std::string, std::string>>& projections,
        const std::vector<std::string>& input_cols,
        const WebGPUWorkgroupSize& wg_size = {64, 1, 1}
    );
};

// =============================================================================
// WebAssembly SIMD128 Primitives (4x32-bit float, 2x64-bit double)
// =============================================================================

class WasmSimd128Kernel {
public:
    // Vectorized 4-lane 32-bit float arithmetic
    static void add_f32(const float* a, const float* b, float* out, size_t count);
    static void mul_f32(const float* a, const float* b, float* out, size_t count);
    static void fma_f32(const float* a, const float* b, const float* c, float* out, size_t count); // a*b + c
    static float sum_f32(const float* data, size_t count);
    static size_t filter_gt_f32(const float* data, float threshold, float* out_filtered, size_t count);

    // Vectorized 2-lane 64-bit float arithmetic
    static void add_f64(const double* a, const double* b, double* out, size_t count);
    static double sum_f64(const double* data, size_t count);
};

// =============================================================================
// In-Browser / Standalone Web Lakehouse Session Orchestrator
// =============================================================================

struct WebQueryTelemetry {
    std::string query_sql;
    double latency_ms = 0.0;
    size_t rows_scanned = 0;
    size_t rows_returned = 0;
    size_t range_requests_issued = 0;
    size_t bytes_streamed_via_range = 0;
    bool wasm_simd_active = true;
    bool webgpu_dispatched = false;
    std::string wgsl_kernel_used;
};

struct WebViewerOptions {
    std::string title = "OpenKL In-Browser Lakehouse";
    bool enable_webgpu = true;
    bool enable_wasm_simd = true;
    size_t page_size = 50;
    std::string theme = "dark"; // "dark" or "light"
    bool include_charts = true;
};

class WebLakehouseSession {
public:
    WebLakehouseSession();
    ~WebLakehouseSession() = default;

    // Register local memory table
    void register_table(const std::string& name, std::shared_ptr<Table> table);

    // Register remote cloud parquet with Range-request streaming
    void register_remote_parquet(const std::string& name, const std::string& url);

    // Execute query within the session
    std::shared_ptr<Table> execute_query(const std::string& query, WebQueryTelemetry* out_telemetry = nullptr);

    // Get telemetry from last executed query
    WebQueryTelemetry get_last_telemetry() const { return last_telemetry_; }

    // Export standalone HTML+WebGPU+Wasm interactive bundle
    std::string export_standalone_html(const std::string& table_name, const WebViewerOptions& options = WebViewerOptions()) const;

    // Table inspection
    bool has_table(const std::string& name) const;
    std::vector<std::string> list_tables() const;
    std::shared_ptr<Table> get_table(const std::string& name) const;

private:
    std::unordered_map<std::string, std::shared_ptr<Table>> tables_;
    std::unordered_map<std::string, std::string> remote_urls_;
    mutable WebQueryTelemetry last_telemetry_;
};

} // namespace web
} // namespace openkl
