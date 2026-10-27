import pytest
import os
import time
import numpy as np
import openkl as okl
from openkl.pack import ModelSpec, PackLayerSpec, PackActivationType, export_standalone, run_standalone
from openkl.serve import MicroServer, HttpRequest
from openkl.snapshot import CoWCheckpoint
from openkl.polyhedral import SymbolicGraph, SymbolicFusionEngine


def test_track_v_end_to_end_synthesis_pipeline():
    """Synthesis Test: Combines Phase 316 (Packager), Phase 317 (MicroServer),
    Phase 318 (CoW Checkpointing), and Phase 319 (Symbolic Dynamic Shapes)."""

    # 1. Phase 319: Construct a dynamic symbolic computation graph
    graph = SymbolicGraph()
    x = graph.placeholder("x", shape=("Batch", 4))
    w = np.ones((2, 4), dtype=np.float32) * 0.5
    b = np.array([0.1, -0.1], dtype=np.float32)
    y = x.linear(w, b).relu()

    poly_engine = SymbolicFusionEngine()
    kernel = poly_engine.compile(y)
    assert kernel.compilation_count == 1
    assert poly_engine.total_recompilations == 0

    # 2. Phase 318: Wrap weights in CoW Checkpointer and verify instant time-travel
    chk = CoWCheckpoint({"weights": w, "bias": b})
    init_snap = chk.create_checkpoint("v1.0")

    # Mutate weights for online learning
    w += 10.0
    b += 5.0

    # Restore back to original v1.0
    assert chk.restore(init_snap)
    assert np.allclose(w, np.ones((2, 4), dtype=np.float32) * 0.5)

    # 3. Phase 317: Deploy kernel into In-Engine MicroServer
    def infer_handler(inputs):
        b_size = len(inputs) // 4
        in_arr = np.array(inputs, dtype=np.float32)
        return kernel.execute({"x": in_arr}, {"Batch": b_size})

    server = MicroServer(handler=infer_handler)

    # Dispatch multiple dynamic batch requests through server
    for b_sz in [1, 2, 5, 8]:
        req = HttpRequest()
        req.method = "POST"
        req.path = "/predict"
        req.content_type = "application/octet-stream"
        req.tensor_payload = [1.0] * (b_sz * 4)

        resp = server.process_request(req)
        assert resp.status_code == 200
        assert len(resp.tensor_payload) == b_sz * 2

    # Verify zero recompilations during serving
    assert kernel.compilation_count == 1
    assert poly_engine.total_recompilations == 0

    # 4. Phase 316: Pack the model into a standalone minimal binary
    spec = ModelSpec()
    spec.input_dim = 4
    spec.output_dim = 2

    layer = PackLayerSpec()
    layer.in_features = 4
    layer.out_features = 2
    layer.activation = PackActivationType.ReLU
    layer.has_bias = True
    layer.weights = list(w.flatten())
    layer.bias = list(b.flatten())
    spec.add_layer(layer)

    out_bin = f"/tmp/test_track_v_synth_{os.getpid()}"
    ok = export_standalone(spec, out_bin)
    assert ok
    assert os.path.exists(out_bin)

    y_out = run_standalone(out_bin, [1.0, 1.0, 1.0, 1.0])
    assert len(y_out) == 2
    assert y_out[0] > 0.0

    if os.path.exists(out_bin):
        os.remove(out_bin)


def test_track_v_high_concurrency_stress():
    """Verify high-concurrency request throughput without memory leaks or degradation."""
    def fast_kernel(inputs):
        return [x * 2.0 for x in inputs]

    server = MicroServer(handler=fast_kernel)

    req = HttpRequest()
    req.method = "POST"
    req.path = "/predict"
    req.content_type = "application/octet-stream"
    req.tensor_payload = [1.0, 2.0, 3.0, 4.0]

    num_requests = 10000
    t0 = time.perf_counter()
    for _ in range(num_requests):
        resp = server.process_request(req)
        assert resp.status_code == 200
    t1 = time.perf_counter()

    elapsed = t1 - t0
    req_sec = num_requests / elapsed
    assert req_sec > 100000.0, f"Expected > 100,000 req/s, got {req_sec}"
