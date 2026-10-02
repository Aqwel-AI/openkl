"""
Tests for Phase 38: Just-In-Time (JIT) Dynamic Shader & Kernel Code Generation (openkl.codegen).
"""

import math
import numpy as np
import pytest
import openkl as okl
from openkl.codegen import (
    ShaderTarget,
    AggOp,
    ASTNode,
    KernelSpec,
    KernelExecutionResult,
    CodeGenEngine,
    col,
    lit,
    select,
    sqrt,
    exp,
    log,
    abs_,
    sum_,
    min_,
    max_,
    count_,
    avg_,
)


def test_ast_construction_and_operators():
    """Verify AST node creation, operator overloads, and string representations."""
    c_a = col("a")
    c_b = col("b")
    c_c = col("c")

    # Binary arithmetic
    add_node = c_a + c_b
    sub_node = c_a - 5.0
    mul_node = 2.5 * c_b
    div_node = c_c / 4.0
    assert str(add_node) == "(col(a) + col(b))"
    assert "col(a)" in str(sub_node)
    assert "col(b)" in str(mul_node)

    # Comparisons and logical operators
    cmp_gt = c_a > 10.0
    cmp_lt = c_b <= 50.0
    compound_filter = cmp_gt & cmp_lt
    assert ">" in str(cmp_gt)
    assert "<=" in str(cmp_lt)
    assert "&&" in str(compound_filter)

    # Intrinsics
    sqrt_node = sqrt(c_a)
    exp_node = exp(c_b)
    abs_node = abs_(c_c)
    assert "sqrt(" in str(sqrt_node)
    assert "exp(" in str(exp_node)
    assert "abs(" in str(abs_node)

    # Branchless select
    sel_node = select(c_a > 0.0, c_b, c_c)
    assert "select(" in str(sel_node)


def test_codegen_source_emitters():
    """Verify code generators produce valid Metal MSL, CUDA PTX, and C++ source code."""
    spec = KernelSpec()
    spec.kernel_name = "lakehouse_fused_kernel"
    spec.input_cols = ["revenue", "discount", "tax"]
    spec.filter_condition = (col("discount") > 0.05) & (col("tax") < 0.20)
    spec.projections = [
        ("net_revenue", col("revenue") * (lit(1.0) - col("discount")) * (lit(1.0) + col("tax")))
    ]

    # Metal MSL
    msl = CodeGenEngine.generate_metal_msl(spec)
    assert "kernel void lakehouse_fused_kernel" in msl
    assert "#include <metal_stdlib>" in msl
    assert "in_0" in msl and "in_1" in msl and "in_2" in msl
    assert "out_0[gid]" in msl
    assert "pass_filter" in msl

    # CUDA PTX
    cuda = CodeGenEngine.generate_cuda_ptx(spec)
    assert "extern \"C\" __global__ void lakehouse_fused_kernel" in cuda
    assert "blockDim.x" in cuda
    assert "out_0[gid]" in cuda

    # C++ SIMD
    cpp = CodeGenEngine.generate_cpp_source(spec)
    assert "#pragma omp parallel for simd" in cpp
    assert "out_0[gid]" in cpp


def test_dataframe_fused_pipeline_cpu():
    """Verify DataFrame fused execution using explicit CPU SIMD backend."""
    df = okl.DataFrame({
        "x": [1.0, 2.0, 3.0, 4.0, 5.0],
        "y": [10.0, 20.0, 30.0, 40.0, 50.0],
    })

    # Output = (x * 10 + y), for x >= 3.0
    res_df, aggs = df.fused_pipeline(
        projections={"val": col("x") * 10.0 + col("y")},
        filter_condition=col("x") >= 3.0,
        aggregates=[
            sum_(col("val"), "sum_val"),
            min_(col("val"), "min_val"),
            max_(col("val"), "max_val"),
            count_(name="count_val"),
            avg_(col("val"), "avg_val"),
        ],
        target="cpu",
    )

    vals = res_df["val"].to_numpy()
    assert len(vals) == 5
    # Rows 0, 1 filtered out (branchless 0)
    assert vals[0] == 0.0
    assert vals[1] == 0.0
    # Rows 2, 3, 4:
    # Row 2: 3 * 10 + 30 = 60
    # Row 3: 4 * 10 + 40 = 80
    # Row 4: 5 * 10 + 50 = 100
    assert vals[2] == 60.0
    assert vals[3] == 80.0
    assert vals[4] == 100.0

    # Reductions:
    # sum = 60 + 80 + 100 = 240
    # min = 60
    # max = 100
    # count = 3
    # avg = 80
    assert pytest.approx(aggs["sum_val"], rel=1e-4) == 240.0
    assert pytest.approx(aggs["min_val"], rel=1e-4) == 60.0
    assert pytest.approx(aggs["max_val"], rel=1e-4) == 100.0
    assert aggs["count_val"] == 3.0
    assert pytest.approx(aggs["avg_val"], rel=1e-4) == 80.0


def test_dataframe_fused_pipeline_gpu_metal_and_caching():
    """Verify DataFrame fused execution using Apple Metal GPU backend and pipeline caching."""
    df = okl.DataFrame({
        "p": [2.0, 3.0, 4.0, 5.0],
        "q": [8.0, 12.0, 16.0, 20.0],
    })

    target = "metal" if okl.is_metal_available() else "cpu"

    # First compile & execution
    res1 = df.codegen.compile(
        projections={
            "prod": col("p") * col("q"),
            "scaled": (col("p") + col("q")) * 2.0,
        },
        filter_condition=col("p") > 2.5,
        target=target,
    )

    assert not res1.cache_hit
    assert res1.rows_processed == 4
    assert len(res1.generated_source) > 0

    tbl1 = okl.DataFrame(res1.projected_table)
    prod = tbl1["prod"].to_numpy()
    # Row 0: p=2.0 (filtered out) -> 0.0
    assert prod[0] == 0.0
    # Row 1: p=3.0, q=12.0 -> 36.0
    assert pytest.approx(prod[1], rel=1e-4) == 36.0
    # Row 2: p=4.0, q=16.0 -> 64.0
    assert pytest.approx(prod[2], rel=1e-4) == 64.0
    # Row 3: p=5.0, q=20.0 -> 100.0
    assert pytest.approx(prod[3], rel=1e-4) == 100.0

    # Second execution with identical pipeline: MUST hit compilation cache
    res2 = df.codegen.compile(
        projections={
            "prod": col("p") * col("q"),
            "scaled": (col("p") + col("q")) * 2.0,
        },
        filter_condition=col("p") > 2.5,
        target=target,
    )
    assert res2.cache_hit


def test_codegen_math_intrinsics_and_select():
    """Verify math functions (sqrt, abs, select) in fused pipeline."""
    df = okl.DataFrame({
        "val": [4.0, 9.0, 16.0, 25.0, -10.0],
    })

    # If val > 0, sqrt(val), else abs(val)
    expr = select(col("val") > 0.0, sqrt(col("val")), abs_(col("val")))

    out_df = df.fused_pipeline(
        projections={"res": expr},
        target="auto",
    )

    res = out_df["res"].to_numpy()
    assert res[0] == pytest.approx(2.0, rel=1e-4)
    assert res[1] == pytest.approx(3.0, rel=1e-4)
    assert res[2] == pytest.approx(4.0, rel=1e-4)
    assert res[3] == pytest.approx(5.0, rel=1e-4)
    assert res[4] == pytest.approx(10.0, rel=1e-4)
