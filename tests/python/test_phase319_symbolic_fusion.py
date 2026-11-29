import pytest
import numpy as np
import openkl as okl
from openkl.polyhedral import SymbolicGraph, SymbolicFusionEngine, placeholder


def test_symbolic_graph_construction_and_fused_execution():
    """Verify building a dynamic symbolic graph and executing across dynamic shapes."""
    graph = SymbolicGraph()
    x = graph.placeholder("x", shape=("Batch", 4))
    
    # Layer 1: Linear + GELU
    w1 = np.ones((8, 4), dtype=np.float32) * 0.5
    b1 = np.ones(8, dtype=np.float32) * 0.1
    h1 = x.linear(w1, b1).gelu()

    # Layer 2: Linear + BiasAdd
    w2 = np.ones((2, 8), dtype=np.float32) * 0.25
    b2 = np.array([1.0, 2.0], dtype=np.float32)
    y = h1.linear(w2, b2)

    engine = SymbolicFusionEngine()
    kernel = engine.compile(y)

    assert kernel.compilation_count == 1
    assert engine.total_compilations == 1
    assert engine.total_recompilations == 0

    # Run for dynamic batch sizes: 1, 3, 16
    for b_size in [1, 3, 16]:
        inputs = np.ones((b_size, 4), dtype=np.float32)
        out = kernel.execute({"x": inputs}, {"Batch": b_size})
        assert len(out) == b_size * 2
        # Check values
        assert out[0] > 0.0

    # Verify zero recompilation overhead
    assert kernel.compilation_count == 1
    assert kernel.execution_count == 3
    assert engine.total_compilations == 1
    assert engine.total_recompilations == 0


def test_zero_recompilation_across_50_dynamic_batch_sizes():
    """Verify that passing 50 different dynamic batch sizes incurs EXACTLY 0 recompilations."""
    graph = SymbolicGraph()
    x = graph.placeholder("tokens", shape=("Batch", "Seq", 32))
    
    # Fused Attention-MLP style feed-forward projection: x -> linear -> relu -> linear
    w1 = np.random.randn(64, 32).astype(np.float32) * 0.1
    b1 = np.zeros(64, dtype=np.float32)
    h = x.linear(w1, b1).relu()

    w2 = np.random.randn(16, 64).astype(np.float32) * 0.1
    b2 = np.ones(16, dtype=np.float32)
    out_tensor = h.linear(w2, b2)

    engine = SymbolicFusionEngine()
    kernel = engine.compile(out_tensor)

    # 50 dynamic batch sizes and sequence lengths
    dynamic_batches = [
        1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 13, 15, 16, 17, 19, 21, 23, 24, 25, 27,
        29, 31, 32, 33, 35, 37, 39, 41, 43, 45, 47, 48, 49, 51, 53, 55, 57, 59,
        61, 63, 64, 65, 71, 79, 83, 89, 97, 101, 113, 128
    ]

    for b in dynamic_batches:
        seq_len = 8
        in_arr = np.random.randn(b * seq_len * 32).astype(np.float32)
        res = kernel.execute({"tokens": in_arr}, {"Batch": b, "Seq": seq_len})
        assert len(res) == b * seq_len * 16

    # Verify compilation happened exactly once, zero recompilations across all 50 runs!
    assert kernel.compilation_count == 1
    assert kernel.execution_count == 50
    assert engine.total_compilations == 1
    assert engine.total_recompilations == 0
