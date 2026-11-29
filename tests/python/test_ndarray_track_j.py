import pytest
import numpy as np
import openkl as okl
import openkl.numpy as knp
from openkl.jit import (
    GraphIR,
    FusionPass,
    StaticMemoryPlanner,
    JITCompiler,
    JITOpCode,
    FusionPattern,
    compile,
    jit,
    exp,
    log,
    sqrt,
    sin,
    cos,
    tanh,
    relu,
    gelu,
    silu,
    sigmoid,
    fma,
    clamp,
    where
)


def test_phase_251_graph_ir_and_ssa_tape():
    g = GraphIR()
    x = g.add_input("x", [128], okl.DataType.Float32)
    y = g.add_input("y", [128], okl.DataType.Float32)
    c = g.add_constant(3.14, [128], okl.DataType.Float32)
    
    mul = g.add_op(JITOpCode.Mul, [x, y])
    add = g.add_op(JITOpCode.Add, [mul, c])
    dead = g.add_op(JITOpCode.Sub, [x, y])
    
    g.mark_output(add)
    assert g.num_nodes() == 6
    
    g.dead_code_elimination()
    assert g.num_nodes() == 5
    
    topo = g.topological_sort()
    assert len(topo) == 5
    
    ir_text = g.dump_ir()
    assert "Input" in ir_text
    assert "Constant" in ir_text
    assert "Mul" in ir_text
    assert "Add" in ir_text
    assert "OUTPUT" in ir_text


def test_phase_252_loop_fusion_synthesizer():
    g = GraphIR()
    x = g.add_input("x", [256], okl.DataType.Float32)
    y = g.add_input("y", [256], okl.DataType.Float32)
    
    mul = g.add_op(JITOpCode.Mul, [x, y])
    exp_node = g.add_op(JITOpCode.Exp, [mul])
    sum_node = g.add_op(JITOpCode.Sum, [exp_node])
    g.mark_output(sum_node)
    
    pass_ = FusionPass()
    groups = pass_.partition(g)
    assert len(groups) > 0
    assert groups[0].pattern == FusionPattern.FusedReduction
    
    plan_text = pass_.dump_fusion_plan(g, groups)
    assert "FusedGroup" in plan_text
    assert "FusedReduction" in plan_text


def test_phase_253_static_memory_planner():
    g = GraphIR()
    a = g.add_input("a", [1000], okl.DataType.Float32)
    b = g.add_input("b", [1000], okl.DataType.Float32)
    t1 = g.add_op(JITOpCode.Add, [a, b])
    t2 = g.add_op(JITOpCode.Mul, [t1, a])
    t3 = g.add_op(JITOpCode.Relu, [t2])
    g.mark_output(t3)
    
    pass_ = FusionPass()
    groups = pass_.partition(g)
    
    planner = StaticMemoryPlanner()
    planner.plan(g, groups)
    
    assert planner.total_unfused_bytes > 0
    assert planner.total_planned_bytes > 0
    assert planner.memory_savings_ratio >= 1.0
    
    mem_plan = planner.dump_memory_plan()
    assert "Shared Buffers" in mem_plan
    assert "Memory Savings" in mem_plan


def test_phase_254_dynamic_kernel_compiler_and_codegen():
    g = GraphIR()
    a = g.add_input("a", [4], okl.DataType.Float32)
    b = g.add_input("b", [4], okl.DataType.Float32)
    c = g.add_constant(2.0, [4], okl.DataType.Float32)
    
    mul = g.add_op(JITOpCode.Mul, [a, b])
    add = g.add_op(JITOpCode.Add, [mul, c])
    out_node = g.add_op(JITOpCode.Relu, [add])
    g.mark_output(out_node)
    
    kernel = JITCompiler.compile(g)
    assert kernel is not None
    
    a_arr = knp.array([1.0, -3.0, 2.0, -1.0], dtype="float32")
    b_arr = knp.array([2.0,  1.0, 3.0,  4.0], dtype="float32")
    
    res = kernel.execute_single([a_arr._handle, b_arr._handle])
    res_np = knp.ndarray(res).to_numpy()
    
    # 1*2 + 2 = 4 -> relu = 4
    # -3*1 + 2 = -1 -> relu = 0
    # 2*3 + 2 = 8 -> relu = 8
    # -1*4 + 2 = -2 -> relu = 0
    expected = np.array([4.0, 0.0, 8.0, 0.0], dtype=np.float32)
    np.testing.assert_allclose(res_np, expected, rtol=1e-5, atol=1e-5)
    
    cpp_src = JITCompiler.emit_cpp(g)
    assert "openkl_fused_kernel" in cpp_src
    msl_src = JITCompiler.emit_metal_msl(g)
    assert "kernel void openkl_fused_kernel" in msl_src


def test_phase_255_decorator_fused_affine_relu():
    @okl.compile
    def affine_relu(x, y, bias):
        return relu(x * y + bias)
    
    x_np = np.random.randn(64).astype(np.float32)
    y_np = np.random.randn(64).astype(np.float32)
    bias = 0.5
    
    res = affine_relu(x_np, y_np, bias)
    expected = np.maximum(0.0, x_np * y_np + bias)
    
    np.testing.assert_allclose(res.to_numpy(), expected, rtol=1e-4, atol=1e-4)


def test_phase_255_decorator_transcendental_fusion():
    @knp.jit
    def gaussian_wave(x):
        return exp(-x * x) * sin(x)
    
    x_np = np.linspace(-3.0, 3.0, 100, dtype=np.float32)
    res = gaussian_wave(x_np)
    expected = np.exp(-x_np * x_np) * np.sin(x_np)
    
    np.testing.assert_allclose(res.to_numpy(), expected, rtol=1e-4, atol=1e-4)


def test_phase_255_decorator_fused_reduction_dot():
    @okl.compile
    def dot_product(a, b):
        return (a * b).sum()
    
    a_np = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    b_np = np.array([0.5, 1.0, 2.0, 0.5, 1.0], dtype=np.float32)
    
    res = dot_product(a_np, b_np)
    expected = np.dot(a_np, b_np)
    
    np.testing.assert_allclose(res.to_numpy().item(), expected, rtol=1e-4, atol=1e-4)


def test_phase_255_decorator_activations_gelu_silu():
    @okl.compile
    def gated_mlp(x):
        return silu(x) * gelu(x)
    
    x_np = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)
    res = gated_mlp(x_np)
    
    # Exact Silu * Gelu
    silu_ref = x_np / (1.0 + np.exp(-x_np))
    gelu_ref = 0.5 * x_np * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x_np + 0.044715 * x_np**3)))
    expected = silu_ref * gelu_ref
    
    np.testing.assert_allclose(res.to_numpy(), expected, rtol=1e-3, atol=1e-3)


def test_phase_255_decorator_polymorphic_caching():
    @okl.compile
    def square_plus_one(x):
        return x * x + 1.0
    
    # Run with 1D vector
    v1 = np.ones(10, dtype=np.float32)
    r1 = square_plus_one(v1)
    np.testing.assert_allclose(r1.to_numpy(), 2.0)
    
    # Run with 2D matrix
    v2 = np.ones((5, 4), dtype=np.float32)
    r2 = square_plus_one(v2)
    np.testing.assert_allclose(r2.to_numpy(), 2.0)
    assert r2.shape == (5, 4)
    
    # Verify 2 distinct compiled specializations were cached
    assert square_plus_one.num_specializations == 2


def test_phase_255_multi_output_graph():
    @okl.compile
    def split_transforms(x):
        return x * 2.0, relu(x), exp(x)
    
    x_np = np.array([-1.0, 0.0, 1.0, 2.0], dtype=np.float32)
    o1, o2, o3 = split_transforms(x_np)
    
    np.testing.assert_allclose(o1.to_numpy(), x_np * 2.0, rtol=1e-5)
    np.testing.assert_allclose(o2.to_numpy(), np.maximum(0.0, x_np), rtol=1e-5)
    np.testing.assert_allclose(o3.to_numpy(), np.exp(x_np), rtol=1e-4)


def test_phase_255_openkl_ndarray_interop():
    @okl.compile
    def op_chain(x, y):
        return (x + y) * 3.0 - 1.5
    
    arr_x = knp.array([1.0, 2.0, 3.0], dtype="float32")
    arr_y = knp.array([4.0, 5.0, 6.0], dtype="float32")
    
    res = op_chain(arr_x, arr_y)
    assert isinstance(res, knp.ndarray)
    np.testing.assert_allclose(res.to_numpy(), np.array([13.5, 19.5, 25.5], dtype=np.float32), rtol=1e-5)
