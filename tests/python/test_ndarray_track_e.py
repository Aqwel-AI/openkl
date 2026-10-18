"""
Track E Unit Tests: WebAssembly SIMD128 & In-Browser WebGPU Compute Shaders (Phases 226–230).
"""

import pytest
import numpy as np
import tempfile
import os

import openkl as okl
import openkl.numpy as knp
from openkl.wasm import (
    simd_add, simd_sub, simd_mul, simd_div, simd_fma,
    simd_sum, simd_dot, simd_min, simd_max, simd_gemm,
    generate_gemm_shader, generate_elementwise_shader, generate_reduction_shader,
    get_gemm_pipeline_descriptor, get_elementwise_pipeline_descriptor, get_reduction_pipeline_descriptor,
    simulate_gemm, simulate_elementwise, simulate_reduction,
    to_typed_array, from_typed_array, generate_js_binding,
    export_emscripten_manifest,
    generate_in_browser_harness_html, run_in_browser_benchmark
)


def test_phase_226_wasm_simd128_vector_arithmetic():
    """Phase 226: Wasm 2.0 SIMD128 128-bit vector arithmetic kernels."""
    a_np = np.random.randn(100).astype(np.float32)
    b_np = np.random.randn(100).astype(np.float32)
    c_np = np.random.randn(100).astype(np.float32)

    a_knp = knp.array(a_np)
    b_knp = knp.array(b_np)
    c_knp = knp.array(c_np)

    # SIMD Add
    res_add = simd_add(a_knp, b_knp)
    np.testing.assert_allclose(res_add.to_numpy(), a_np + b_np, rtol=1e-5, atol=1e-5)

    # SIMD Sub
    res_sub = simd_sub(a_knp, b_knp)
    np.testing.assert_allclose(res_sub.to_numpy(), a_np - b_np, rtol=1e-5, atol=1e-5)

    # SIMD Mul
    res_mul = simd_mul(a_knp, b_knp)
    np.testing.assert_allclose(res_mul.to_numpy(), a_np * b_np, rtol=1e-5, atol=1e-5)

    # SIMD Div
    b_safe_np = np.where(np.abs(b_np) < 0.1, 1.0, b_np).astype(np.float32)
    b_safe_knp = knp.array(b_safe_np)
    res_div = simd_div(a_knp, b_safe_knp)
    np.testing.assert_allclose(res_div.to_numpy(), a_np / b_safe_np, rtol=1e-5, atol=1e-5)

    # SIMD FMA (a * b + c)
    res_fma = simd_fma(a_knp, b_knp, c_knp)
    np.testing.assert_allclose(res_fma.to_numpy(), a_np * b_np + c_np, rtol=1e-5, atol=1e-5)


def test_phase_226_wasm_simd128_reductions():
    """Phase 226: Wasm 2.0 SIMD128 horizontal reductions."""
    a_np = np.random.uniform(1.0, 10.0, 128).astype(np.float32)
    b_np = np.random.uniform(1.0, 10.0, 128).astype(np.float32)
    a_knp = knp.array(a_np)
    b_knp = knp.array(b_np)

    # Sum
    res_sum = simd_sum(a_knp)
    np.testing.assert_allclose(res_sum, float(np.sum(a_np)), rtol=1e-4, atol=1e-4)

    # Dot
    res_dot = simd_dot(a_knp, b_knp)
    np.testing.assert_allclose(res_dot, float(np.dot(a_np, b_np)), rtol=1e-4, atol=1e-4)

    # Min & Max
    res_min = simd_min(a_knp)
    res_max = simd_max(a_knp)
    assert abs(res_min - float(np.min(a_np))) < 1e-5
    assert abs(res_max - float(np.max(a_np))) < 1e-5


def test_phase_226_wasm_simd128_gemm():
    """Phase 226: Wasm 2.0 SIMD128 micro-kernel tiled GEMM."""
    M, K, N = 32, 24, 40
    a_np = np.random.randn(M, K).astype(np.float32)
    b_np = np.random.randn(K, N).astype(np.float32)

    a_knp = knp.array(a_np)
    b_knp = knp.array(b_np)

    c_knp = simd_gemm(a_knp, b_knp)
    c_np = a_np @ b_np
    np.testing.assert_allclose(c_knp.to_numpy(), c_np, rtol=1e-3, atol=1e-3)

    # Scaled GEMM with alpha and beta
    c_init_np = np.ones((M, N), dtype=np.float32)
    c_init_knp = knp.array(c_init_np)
    c_scaled_knp = simd_gemm(a_knp, b_knp, alpha=2.0, beta=0.5)
    # Note: simd_gemm creates fresh C and scales initial C with beta (which is 0 when fresh)
    np.testing.assert_allclose(c_scaled_knp.to_numpy(), 2.0 * (a_np @ b_np), rtol=1e-3, atol=2e-3)


def test_phase_227_wgsl_shader_generation():
    """Phase 227: In-Browser WebGPU WGSL shader code generation."""
    # GEMM Shader
    gemm_wgsl = generate_gemm_shader(16)
    assert "@compute @workgroup_size(16, 16, 1)" in gemm_wgsl
    assert "var<workgroup> tileA: array<array<f32, 16>, 16>;" in gemm_wgsl
    assert "var<workgroup> tileB: array<array<f32, 16>, 16>;" in gemm_wgsl
    assert "workgroupBarrier();" in gemm_wgsl
    assert "uniforms.alpha * acc + uniforms.beta * prev" in gemm_wgsl

    # Elementwise Shaders
    gelu_wgsl = generate_elementwise_shader("gelu")
    assert "0.7978845608" in gelu_wgsl
    assert "@compute @workgroup_size(64, 1, 1)" in gelu_wgsl

    relu_wgsl = generate_elementwise_shader("relu")
    assert "max(0.0, A[idx])" in relu_wgsl

    silu_wgsl = generate_elementwise_shader("silu")
    assert "1.0 + exp(-x)" in silu_wgsl

    # Tree Reduction Shader
    red_wgsl = generate_reduction_shader("sum")
    assert "var<workgroup> sdata: array<f32, 64>;" in red_wgsl
    assert "workgroupBarrier();" in red_wgsl


def test_phase_227_wgsl_pipeline_reflection():
    """Phase 227: WebGPU pipeline descriptor reflection and dispatch dimensions."""
    # GEMM Pipeline
    desc_gemm = get_gemm_pipeline_descriptor(M=100, N=200, K=50, tile_size=16)
    assert desc_gemm.name == "webgpu_tiled_gemm_16x16"
    assert desc_gemm.workgroup_size_x == 16
    assert desc_gemm.workgroup_size_y == 16
    assert desc_gemm.dispatch_x == 13  # ceil(200 / 16)
    assert desc_gemm.dispatch_y == 7   # ceil(100 / 16)
    assert len(desc_gemm.bindings) == 4

    # Elementwise Pipeline
    desc_elem = get_elementwise_pipeline_descriptor(length=1000, op="add")
    assert desc_elem.workgroup_size_x == 64
    assert desc_elem.dispatch_x == 16  # ceil(1000 / 64)
    assert len(desc_elem.bindings) == 4

    desc_unary = get_elementwise_pipeline_descriptor(length=1000, op="relu")
    assert len(desc_unary.bindings) == 3

    # Reduction Pipeline
    desc_red = get_reduction_pipeline_descriptor(length=256, op="sum")
    assert desc_red.dispatch_x == 4
    assert len(desc_red.bindings) == 3


def test_phase_227_wgsl_software_simulation():
    """Phase 227: WebGPU WGSL software simulator verifying exact numerical parity."""
    a_np = np.random.randn(8, 6).astype(np.float32)
    b_np = np.random.randn(6, 10).astype(np.float32)
    a_knp = knp.array(a_np)
    b_knp = knp.array(b_np)

    # GEMM Simulation
    c_sim = simulate_gemm(a_knp, b_knp)
    np.testing.assert_allclose(c_sim.to_numpy(), a_np @ b_np, rtol=1e-5, atol=1e-5)

    # Elementwise Simulation (ReLU)
    v_np = np.array([-2.0, -1.0, 0.0, 1.5, 3.0], dtype=np.float32)
    v_knp = knp.array(v_np)
    relu_sim = simulate_elementwise(v_knp, op="relu")
    np.testing.assert_allclose(relu_sim.to_numpy(), np.maximum(0.0, v_np))

    # Reduction Simulation (Sum)
    red_sum = simulate_reduction(v_knp, op="sum")
    assert abs(red_sum - float(np.sum(v_np))) < 1e-5


def test_phase_228_typed_array_bridge():
    """Phase 228: Zero-copy JavaScript TypedArray bridge."""
    arr = knp.array([10.0, 20.0, 30.0, 40.0], dtype="float32")
    view = to_typed_array(arr)

    assert view.type_name == "Float32Array"
    assert view.length == 4
    assert view.byte_length == 16
    assert view.bytes_per_element == 4
    assert len(view) == 4

    js_expr = generate_js_binding(view, "Module.HEAPF32.buffer")
    assert "new Float32Array(Module.HEAPF32.buffer" in js_expr
    assert f", {view.byte_offset}, 4)" in js_expr

    # Reconstruct NDArray from TypedArray view without copying
    reconstructed = from_typed_array(view, shape=(2, 2))
    assert reconstructed.shape == (2, 2)
    np.testing.assert_allclose(reconstructed.to_numpy().flatten(), [10.0, 20.0, 30.0, 40.0])


def test_phase_228_typed_array_multi_dtypes():
    """Phase 228: JavaScript TypedArray support across integer and float data types."""
    types_to_check = [
        ("float64", "Float64Array", 8),
        ("int32", "Int32Array", 4),
        ("int8", "Int8Array", 1),
        ("uint8", "Uint8Array", 1),
    ]
    for dt, expected_name, expected_bytes in types_to_check:
        arr = knp.zeros((8,), dtype=dt)
        view = to_typed_array(arr)
        assert view.type_name == expected_name
        assert view.bytes_per_element == expected_bytes
        assert view.byte_length == 8 * expected_bytes


def test_phase_229_emscripten_pyodide_manifest():
    """Phase 229: Emscripten/Pyodide manifest and compiler options generation."""
    manifest = export_emscripten_manifest()
    assert manifest["name"] == "openkl-wasm"
    assert manifest["features"]["simd128"] is True
    assert manifest["features"]["webgpu_compute"] is True
    assert "_openkl_wasm_simd_add_f32" in manifest["exported_functions"]
    assert "_openkl_wasm_get_wgsl_gemm" in manifest["exported_functions"]
    assert manifest["pyodide"]["supported"] is True

    # Test writing to disk
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "openkl.wasm.json")
        saved = export_emscripten_manifest(path)
        assert os.path.exists(path)
        assert saved["architecture"] == "wasm32"


def test_phase_230_in_browser_harness_html():
    """Phase 230: In-browser test harness HTML document generation."""
    html = generate_in_browser_harness_html("Custom Title OpenKL")
    assert "<!DOCTYPE html>" in html
    assert "Custom Title OpenKL" in html
    assert "navigator.gpu" in html
    assert "WebAssembly.validate" in html
    assert "var<workgroup> tileA" in html


def test_phase_230_in_browser_benchmark_execution():
    """Phase 230: In-browser software simulation benchmark execution."""
    bench = run_in_browser_benchmark(M=32, N=32, K=32, trials=3)
    assert "simd128_latency_ms" in bench
    assert "scalar_latency_ms" in bench
    assert "simd128_gflops" in bench
    assert "simd128_speedup" in bench
    assert bench["numeric_diff_max"] < 1e-4
    assert bench["simd128_latency_ms"] >= 0.0
