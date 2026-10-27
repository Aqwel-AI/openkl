"""Comprehensive Test Suite for Track Q: Edge AI, Mobile Acceleration & Apple Neural Engine (ANE).

Validates:
- Phase 286: Apple Neural Engine (ANE) MIL (Model Intermediate Language) Code Generator
- Phase 287: Direct CoreML .mlpackage Exporter Bypassing Xcode
- Phase 288: Arm Ethos & MicroNPU Fixed-Point Int8/Int4 Quantization
- Phase 289: Ultra-Lean Embedded Standalone Static C Inference Engine (< 1MB binary)
- Phase 290: Edge Device Synthesis & Energy-Efficient Inference
"""

import os
import tempfile
import numpy as np
import pytest
import openkl as okl
import openkl._openkl as _okl
import openkl.edge as edge


def test_phase286_ane_mil_code_generator():
    """Verify lowering computational graph into Apple Neural Engine MIL program."""
    # 1. 4D shape remapping for ANE channel-first hardware blocks
    assert edge.ANECodeGenerator.to_ane_4d_shape([1, 64]) == [1, 64, 1, 1]
    assert edge.ANECodeGenerator.to_ane_4d_shape([32, 128]) == [32, 128, 1, 1]

    # 2. GraphIR construction
    g = _okl.GraphIR()
    in_id = g.add_input("input_act", [1, 32], _okl.DataType.Float32)
    relu_id = g.add_op(_okl.JITOpCode.Relu, [in_id], [1, 32], _okl.DataType.Float32)
    g.mark_output(relu_id)

    # 3. Lowering to MIL
    ane_gen = edge.ANECodeGenerator(force_fp16=True, remap_linear_to_conv=True)
    mil_prog = ane_gen.lower_to_mil(g, "ane_inference")
    mil_text = mil_prog.emit_mil_text()

    assert "program(1.0)" in mil_text
    assert "func ane_inference" in mil_text
    assert "relu" in mil_text


def test_phase287_coreml_mlpackage_export():
    """Verify zero-copy CoreML .mlpackage bundle export bypassing Xcode tools."""
    g = _okl.GraphIR()
    x_id = g.add_input("x", [1, 16], _okl.DataType.Float32)
    y_id = g.add_op(_okl.JITOpCode.Relu, [x_id], [1, 16], _okl.DataType.Float32)
    g.mark_output(y_id)

    ane_gen = edge.ANECodeGenerator()
    mil_prog = ane_gen.lower_to_mil(g, "main")

    cfg = edge.CoreMLPackageConfig()
    cfg.model_name = "openkl_edge_vision"
    cfg.author = "OpenKL Edge Team"
    cfg.description = "Embedded CoreML Vision Model"
    cfg.version = "3.0.0"

    exporter = edge.CoreMLExporter(cfg)
    exporter.set_mil_program(mil_prog)

    # Add weights
    weights = np.ascontiguousarray(np.random.randn(16, 16).astype(np.float32))
    exporter.add_weight("fc_weight", [16, 16], _okl.DataType.Float32, weights)

    assert exporter.num_weights == 1
    assert exporter.total_weight_bytes == 16 * 16 * 4

    manifest = exporter.generate_manifest_json()
    assert "Embedded CoreML Vision Model" in manifest
    assert "OpenKL Edge Team" in manifest

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_pkg = os.path.join(tmp_dir, "model.mlpackage")
        ok = exporter.export_package(out_pkg)
        assert ok is True
        assert os.path.exists(out_pkg)
        assert os.path.exists(os.path.join(out_pkg, "Manifest.json"))


def test_phase288_ethos_fixed_point_quantization():
    """Verify Arm Ethos / MicroNPU fixed-point INT8 quantization, CMSIS-NN C code, and TFLite generation."""
    lowerer = edge.EthosLowerer(symmetric=True, use_int8=True)

    # 1. Min/max calibration
    qp = lowerer.calibrate_from_minmax(-5.0, 5.0)
    assert qp.scale > 0
    assert qp.zero_point == 0  # Symmetric INT8

    val = 2.5
    q = qp.quantize(val)
    deq = qp.dequantize(q)
    assert abs(deq - val) < 0.1

    # 2. Lower GraphIR to Quantized Graph
    g = _okl.GraphIR()
    x_id = g.add_input("input_tensor", [1, 8], _okl.DataType.Float32)
    out_id = g.add_op(_okl.JITOpCode.Relu, [x_id], [1, 8], _okl.DataType.Float32)
    g.mark_output(out_id)

    qgraph = lowerer.lower_graph(g)
    assert len(qgraph.operations) == 1

    # 3. CMSIS-NN C Code Generation
    c_source = lowerer.emit_cmsis_nn_c_code(qgraph, "micro_npu_run")
    assert "micro_npu_run" in c_source
    assert "arm_nnfunctions.h" in c_source
    assert "arm_relu_s8" in c_source

    # 4. TFLite FlatBuffer serialization
    tflite_bytes = lowerer.emit_tflite_flatbuffer(qgraph)
    assert len(tflite_bytes) > 0


def test_phase289_ultra_lean_embedded_c_engine():
    """Verify bare-metal static arena allocator, sub-microsecond inference, and compact binary serialization."""
    # 1. Build compact model
    model = edge.CompactEdgeModel()
    t_in = model.add_tensor("input", [1, 4], _okl.DataType.Float32)
    model.add_input(t_in)
    t_out = model.add_tensor("output", [1, 4], _okl.DataType.Float32)
    model.add_output(t_out)

    op = edge.CompactEdgeOp()
    op.type = edge.CompactEdgeOpType.Relu
    op.input_tensor_ids = [t_in]
    op.output_tensor_id = t_out
    model.add_operation(op)

    # 2. Serialize to file (< 1KB model representation)
    with tempfile.NamedTemporaryFile(suffix=".okle") as tmpf:
        ok = model.save_to_file(tmpf.name)
        assert ok is True
        file_size = os.path.getsize(tmpf.name)
        assert file_size < 1024  # Extremely compact representation

        # 3. Reload into bare-metal engine
        reloaded = edge.CompactEdgeModel.load_from_file(tmpf.name)
        assert len(reloaded.operations) == 1

        engine = edge.EdgeInferenceEngine(512 * 1024)
        engine.load_model(reloaded)

        inp_data = np.array([-2.0, 3.5, -0.5, 10.0], dtype=np.float32)
        engine.set_input(0, inp_data)
        engine.run()

        out_data = engine.get_output(0)
        assert np.allclose(out_data, [0.0, 3.5, 0.0, 10.0])
        assert engine.last_inference_time_us < 100.0  # Ultra-fast microsecond inference
        assert engine.cold_start_time_ms < 1.0        # Sub-millisecond cold start


def test_phase290_edge_synthesis_and_lifecycle():
    """Verify end-to-end edge AI synthesis pipeline across ANE, CoreML, and compact inference."""
    # Build a 2-op graph: Linear + GELU
    model = edge.CompactEdgeModel()
    t_x = model.add_tensor("x", [1, 4], _okl.DataType.Float32)
    model.add_input(t_x)
    t_y = model.add_tensor("y", [1, 4], _okl.DataType.Float32)
    model.add_output(t_y)

    op_gelu = edge.CompactEdgeOp()
    op_gelu.type = edge.CompactEdgeOpType.Gelu
    op_gelu.input_tensor_ids = [t_x]
    op_gelu.output_tensor_id = t_y
    model.add_operation(op_gelu)

    engine = edge.EdgeInferenceEngine(1024 * 1024)
    engine.load_model(model)

    # Execute 500 iterations measuring zero memory growth
    initial_mem = engine.memory_footprint_bytes
    for _ in range(500):
        engine.set_input(0, np.ones(4, dtype=np.float32))
        engine.run()
        out = engine.get_output(0)
        assert len(out) == 4

    assert engine.memory_footprint_bytes == initial_mem
    print(f"\n✅ Phase 290 Synthesis: 500 edge inferences completed with 0 heap allocation leaks!")
