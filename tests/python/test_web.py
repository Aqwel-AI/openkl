"""
Tests for Phase 39: Zero-Copy WebGPU & WebAssembly (Wasm 2.0 / SIMD128) Browser Lakehouse Engine (openkl.web).
"""

import os
import tempfile
import pytest
import openkl as okl
from openkl.web import (
    WebGPUWorkgroupSize,
    WGSLShaderGenerator,
    WebQueryTelemetry,
    WebViewerOptions,
    WebLakehouseSession,
    create_web_session,
)
from openkl.codegen import (
    KernelSpec,
    col,
    sum_,
    AggOp,
)


def test_wgsl_shader_generation():
    """Verify W3C WebGPU WGSL compute shader generation."""
    # 1. Vector arithmetic shader
    wg_size = WebGPUWorkgroupSize(128, 1, 1)
    shader_add = WGSLShaderGenerator.generate_vector_arithmetic_wgsl("add", 2, wg_size)
    assert "@compute @workgroup_size(128, 1, 1)" in shader_add
    assert "@binding(0)" in shader_add
    assert "@binding(1)" in shader_add
    assert "fn main(" in shader_add
    assert "+" in shader_add

    # 2. Parallel workgroup reduction shader
    shader_sum = WGSLShaderGenerator.generate_reduction_wgsl("sum", WebGPUWorkgroupSize(64, 1, 1))
    assert "@compute @workgroup_size(64, 1, 1)" in shader_sum
    assert "var<workgroup>" in shader_sum
    assert "workgroupBarrier()" in shader_sum
    assert "sdata[tid]" in shader_sum and "+" in shader_sum

    # 3. Filter & project shader
    shader_fp = WGSLShaderGenerator.generate_filter_project_wgsl(
        filter_expr="col(x) > 10.0",
        projections=[("y", "col(x) * 2.0")],
        input_cols=["x"],
    )
    assert "@compute @workgroup_size(64, 1, 1)" in shader_fp
    assert "in_0" in shader_fp
    assert "out_0" in shader_fp
    assert "col(x) * 2.0" in shader_fp

    # 4. Fused kernel spec to WGSL
    spec = KernelSpec()
    spec.kernel_name = "fused_web_filter"
    spec.input_cols = ["v1", "v2"]
    spec.filter_condition = col("v1") > 0.0
    spec.projections = [("p0", col("v1") * col("v2"))]
    spec.aggregates = [sum_(col("v1"))]

    fused_wgsl = WGSLShaderGenerator.generate_fused_wgsl(spec)
    assert "fused_web_filter" in fused_wgsl
    assert "@compute @workgroup_size" in fused_wgsl
    assert "in_0" in fused_wgsl
    assert "in_1" in fused_wgsl
    assert "out_0" in fused_wgsl


def test_web_lakehouse_session_local_queries():
    """Verify WebLakehouseSession registration and local query execution."""
    df = okl.DataFrame({
        "id": [1, 2, 3, 4, 5],
        "score": [12.5, 45.0, 78.2, 3.1, 99.9],
        "category": [10, 20, 10, 30, 20]
    })

    sess = create_web_session()
    sess.register_table("metrics", df._tbl)

    assert sess.has_table("metrics")
    assert not sess.has_table("non_existent")
    assert "metrics" in sess.list_tables()

    # Query with filter and aggregation
    res_tbl, telemetry = sess.execute_query("SELECT score FROM metrics WHERE score > 20.0")
    assert res_tbl is not None
    assert isinstance(telemetry, WebQueryTelemetry)
    assert telemetry.rows_scanned == 5
    assert telemetry.rows_returned == 3
    assert telemetry.latency_ms >= 0.0
    assert telemetry.wasm_simd_active is True

    # Check last telemetry retrieval
    last_tel = sess.get_last_telemetry()
    assert last_tel.rows_scanned == 5
    assert last_tel.rows_returned == 3


def test_web_lakehouse_session_remote_parquet_streaming():
    """Verify remote object storage Parquet range-request registration and streaming."""
    sess = create_web_session()
    sess.register_remote_parquet("remote_logs", "s3://lakehouse-data/telemetry_2026.parquet")

    assert sess.has_table("remote_logs")
    assert "remote_logs" in sess.list_tables()

    res_tbl, telemetry = sess.execute_query("SELECT * FROM remote_logs LIMIT 10")
    assert res_tbl is not None
    assert telemetry.range_requests_issued > 0
    assert telemetry.bytes_streamed_via_range > 0
    assert "remote_logs" in telemetry.query_sql


def test_export_standalone_html_dashboard():
    """Verify exporting self-contained HTML5+WebGPU+Wasm dashboard."""
    df = okl.DataFrame({
        "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "y": [10.0, 25.0, 15.0, 30.0, 45.0, 60.0]
    })

    opts = WebViewerOptions()
    opts.title = "Sensor Fleet Analytics"
    opts.theme = "dark"
    opts.enable_webgpu = True
    opts.enable_wasm_simd = True
    opts.include_charts = True
    opts.page_size = 25

    sess = create_web_session()
    sess.register_table("sensors", df._tbl)

    html = sess.export_standalone_html("sensors", opts)
    assert "<!DOCTYPE html>" in html
    assert "Sensor Fleet Analytics" in html
    assert "WebGPU" in html
    assert "navigator.gpu" in html
    assert "<svg" in html
    assert "<table>" in html or "class=\"data-table\"" in html or "grid" in html.lower()


def test_dataframe_web_accessor_and_export():
    """Verify df.web accessor and df.export_web_viewer integration."""
    df = okl.DataFrame({
        "device_id": [101, 102, 103, 104],
        "temperature": [21.5, 23.8, 19.4, 25.1],
        "pressure": [1013.2, 1012.8, 1014.1, 1011.9]
    })

    # Test WebAccessor session
    sess = df.web.session("devices")
    assert sess.has_table("devices")
    res_tbl, _ = sess.execute_query("SELECT * FROM devices WHERE temperature > 22.0")
    assert res_tbl.num_rows == 2

    # Test export_html string return
    html = df.web.export_html(title="Device Health Monitor", theme="dark")
    assert "<!DOCTYPE html>" in html
    assert "Device Health Monitor" in html
    assert "temperature" in html

    # Test df.export_web_viewer writing to file
    with tempfile.TemporaryDirectory() as tmpdir:
        out_file = os.path.join(tmpdir, "dashboard.html")
        res_html = df.export_web_viewer(output_path=out_file, title="Saved Dashboard")
        assert os.path.exists(out_file)
        assert os.path.getsize(out_file) > 500
        assert res_html == open(out_file, "r", encoding="utf-8").read()
