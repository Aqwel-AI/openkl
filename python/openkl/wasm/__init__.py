"""
OpenKL WebAssembly (Wasm 2.0) SIMD128 & In-Browser WebGPU (WGSL) Subsystem (Track E, Phases 226–230).
"""

from openkl.wasm.simd import (
    add as simd_add,
    sub as simd_sub,
    mul as simd_mul,
    div as simd_div,
    fma as simd_fma,
    sum as simd_sum,
    dot as simd_dot,
    min as simd_min,
    max as simd_max,
    gemm as simd_gemm
)

from openkl.wasm.wgsl import (
    generate_gemm_shader,
    generate_elementwise_shader,
    generate_reduction_shader,
    get_gemm_pipeline_descriptor,
    get_elementwise_pipeline_descriptor,
    get_reduction_pipeline_descriptor,
    simulate_gemm,
    simulate_elementwise,
    simulate_reduction
)

from openkl.wasm.typed_array import (
    TypedArrayView,
    to_typed_array,
    from_typed_array,
    generate_js_binding
)

from openkl.wasm.emscripten import export_emscripten_manifest
from openkl.wasm.harness import (
    generate_in_browser_harness_html,
    run_in_browser_benchmark
)

try:
    from openkl.extensions.wasm import WasmEngine
except ImportError:
    WasmEngine = None

__all__ = [
    "WasmEngine",
    # SIMD128
    "simd_add",
    "simd_sub",
    "simd_mul",
    "simd_div",
    "simd_fma",
    "simd_sum",
    "simd_dot",
    "simd_min",
    "simd_max",
    "simd_gemm",
    # WGSL
    "generate_gemm_shader",
    "generate_elementwise_shader",
    "generate_reduction_shader",
    "get_gemm_pipeline_descriptor",
    "get_elementwise_pipeline_descriptor",
    "get_reduction_pipeline_descriptor",
    "simulate_gemm",
    "simulate_elementwise",
    "simulate_reduction",
    # TypedArray
    "TypedArrayView",
    "to_typed_array",
    "from_typed_array",
    "generate_js_binding",
    # Emscripten / Pyodide
    "export_emscripten_manifest",
    # Harness & Benchmarks
    "generate_in_browser_harness_html",
    "run_in_browser_benchmark"
]
