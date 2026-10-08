"""Tests for Phase 28 / Phase 87: WebAssembly & WebGPU Columnar Engine."""

import pytest
import openkl as okl
from openkl.wasm import WasmEngine


def test_wgsl_shader_generation():
    """Verify WGSL compute shader templates compile valid syntax."""
    vec_add_wgsl = WasmEngine.generate_wgsl("vector_add")
    assert "@compute" in vec_add_wgsl
    assert "@workgroup_size(64)" in vec_add_wgsl
    assert "out[idx] = a[idx] + b[idx];" in vec_add_wgsl

    red_sum_wgsl = WasmEngine.generate_wgsl("reduction_sum")
    assert "@compute" in red_sum_wgsl
    assert "workgroupBarrier();" in red_sum_wgsl
    assert "output[group_id.x] = sdata[0];" in red_sum_wgsl

    with pytest.raises(ValueError, match="Unknown operation"):
        WasmEngine.generate_wgsl("invalid_kernel")


def test_wasm_query_execution():
    """Verify Wasm-sandboxed query execution."""
    df = okl.DataFrame({"id": [1, 2, 3], "val": [10.5, 20.5, 30.5]})
    res = WasmEngine.execute(df, "SELECT count(*) AS cnt, sum(val) AS total FROM tbl WHERE id >= 2")
    assert len(res) == 1
    assert int(res["cnt"].to_numpy()[0]) == 2
    assert abs(float(res["total"].to_numpy()[0]) - 51.0) < 1e-5


def test_dataframe_to_wasm_dashboard():
    """Verify DataFrame.to_wasm() exports a complete standalone HTML document."""
    df = okl.DataFrame({
        "symbol": ["AAPL", "GOOGL", "MSFT"],
        "price": [182.5, 175.2, 420.8],
        "volume": [1000, 2500, 1800],
    })
    html = df.to_wasm(title="Financial Ticks Explorer")
    assert "<!DOCTYPE html>" in html
    assert "Financial Ticks Explorer" in html
    assert "AAPL" in html
    assert "GOOGL" in html
    assert "OpenKL WebAssembly & WebGPU Columnar Core" in html
    assert "renderTable()" in html
