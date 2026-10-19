import os
import shutil
import tempfile
import numpy as np
import pytest

import openkl as okl
from openkl.jit import GraphIR, JITOpCode
from openkl.edge import (
    # Phase 286
    MILDataType,
    MILTensorType,
    MILOp,
    MILFunction,
    MILProgram,
    ANECodeGenerator,
    # Phase 287
    CoreMLPackageConfig,
    CoreMLWeightMetadata,
    CoreMLExporter,
    # Phase 288
    QuantizationParams,
    EthosOpCode,
    EthosQuantizedOp,
    EthosQuantizedGraph,
    EthosLowerer,
    # Phase 289
    NNAPIDevicePreference,
    NNAPIOperandType,
    NNAPIOperand,
    NNAPIOperation,
    NNAPIModelDescription,
    NNAPICodeGenerator,
    # Phase 290
    EdgeArenaAllocator,
    CompactEdgeOpType,
    CompactTensorDesc,
    CompactEdgeOp,
    CompactEdgeModel,
    EdgeInferenceEngine,
)


def test_phase_286_ane_mil_codegen():
    # 1. Test 4D shape remapping
    s1 = ANECodeGenerator.to_ane_4d_shape([64])
    assert s1 == [1, 64, 1, 1], f"1D shape remap failed: {s1}"

    s2 = ANECodeGenerator.to_ane_4d_shape([2, 128])
    assert s2 == [2, 128, 1, 1], f"2D shape remap failed: {s2}"

    s4 = ANECodeGenerator.to_ane_4d_shape([1, 3, 224, 224])
    assert s4 == [1, 3, 224, 224], f"4D shape preservation failed: {s4}"

    # 2. Lower GraphIR to Apple MIL
    graph = GraphIR()
    in0 = graph.add_input("x", [1, 32], okl.DataType.Float32)
    in1 = graph.add_input("w", [1, 32], okl.DataType.Float32)
    mul_id = graph.add_op(JITOpCode.Mul, [in0, in1], [1, 32], okl.DataType.Float32)
    relu_id = graph.add_op(JITOpCode.Relu, [mul_id], [1, 32], okl.DataType.Float32)
    graph.mark_output(relu_id)

    ane_gen = ANECodeGenerator(force_fp16=True, remap_linear_to_conv=True)
    mil_prog = ane_gen.lower_to_mil(graph, "vision_encoder_ane")
    mil_text = mil_prog.emit_mil_text()

    assert "program(1.0)" in mil_text
    assert "func vision_encoder_ane" in mil_text
    assert "tensor<fp16, [1, 32, 1, 1]>" in mil_text
    assert "mul(" in mil_text
    assert "relu(" in mil_text


def test_phase_287_coreml_exporter():
    cfg = CoreMLPackageConfig()
    cfg.model_name = "mobile_conv_net"
    cfg.author = "OpenKL Edge AI"
    cfg.description = "Zero-copy CoreML Package"
    cfg.compute_unit = "all"
    cfg.weight_alignment = 64

    exporter = CoreMLExporter(cfg)
    exporter.set_mil_text("program(1.0) {\n  func main() {}\n}")

    # Add FP32 weights
    w1 = np.ones((16, 16), dtype=np.float32) * 0.75
    exporter.add_weight("dense1_weights", [16, 16], okl.DataType.Float32, w1)

    assert exporter.num_weights == 1
    assert exporter.total_weight_bytes == 16 * 16 * 4

    manifest_json = exporter.generate_manifest_json()
    assert "Data/com.apple.CoreML/model.mil" in manifest_json
    assert "Data/com.apple.CoreML/weights/weight.bin" in manifest_json
    assert "OpenKL Edge AI" in manifest_json

    # Test weight serialization with 64-byte alignment
    raw_bin, metadata = exporter.serialize_weights()
    assert len(raw_bin) >= 16 * 16 * 4
    assert len(metadata) == 1
    assert metadata[0].offset % 64 == 0
    assert metadata[0].size_bytes == 16 * 16 * 4

    # Test complete directory export
    tmp_dir = tempfile.mkdtemp(prefix="openkl_coreml_test_")
    pkg_path = os.path.join(tmp_dir, "test_model.mlpackage")
    try:
        ok = exporter.export_package(pkg_path)
        assert ok is True
        assert os.path.exists(os.path.join(pkg_path, "Manifest.json"))
        assert os.path.exists(os.path.join(pkg_path, "Data", "com.apple.CoreML", "model.mil"))
        assert os.path.exists(os.path.join(pkg_path, "Data", "com.apple.CoreML", "weights", "weight.bin"))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_phase_288_arm_ethos_lowerer():
    lowerer = EthosLowerer(symmetric=True, use_int8=True)
    qp = lowerer.calibrate_from_minmax(-2.5, 2.5)
    assert qp.zero_point == 0
    assert abs(qp.scale - 2.5 / 127.0) < 1e-4
    assert qp.quantized_multiplier > 0

    # Quantize and dequantize
    q_val = qp.quantize(1.25)
    dq_val = qp.dequantize(q_val)
    assert abs(dq_val - 1.25) < 0.05

    # Calibrate from numpy array
    arr = np.linspace(-10.0, 10.0, 1000, dtype=np.float32)
    qp_arr = lowerer.calibrate_tensor(arr)
    assert qp_arr.zero_point == 0
    assert abs(qp_arr.scale - 10.0 / 127.0) < 1e-3

    # Graph lowering
    graph = GraphIR()
    x = graph.add_input("in0", [1, 16], okl.DataType.Float32)
    y = graph.add_op(JITOpCode.Relu, [x], [1, 16], okl.DataType.Float32)
    graph.mark_output(y)

    qgraph = lowerer.lower_graph(graph)
    assert len(qgraph.inputs) == 1
    assert len(qgraph.outputs) == 1
    assert len(qgraph.operations) == 1
    assert qgraph.operations[0].opcode == EthosOpCode.Relu

    c_code = lowerer.emit_cmsis_nn_c_code(qgraph, "mcu_vision_step")
    assert "arm_relu_s8" in c_code
    assert "void mcu_vision_step" in c_code

    fb = lowerer.emit_tflite_flatbuffer(qgraph)
    assert len(fb) >= 32
    # Verify FlatBuffer identifier "TFL3" at byte index 4
    assert fb[4:8] == b"TFL3"


def test_phase_289_android_nnapi_gen():
    graph = GraphIR()
    x = graph.add_input("input_features", [1, 8], okl.DataType.Float32)
    y = graph.add_input("weights", [1, 8], okl.DataType.Float32)
    mul = graph.add_op(JITOpCode.Mul, [x, y], [1, 8], okl.DataType.Float32)
    graph.mark_output(mul)

    gen = NNAPICodeGenerator(NNAPIDevicePreference.FastSingleAnswer, use_hardware_buffer=True)
    desc = gen.lower_graph(graph)
    assert desc.preference == NNAPIDevicePreference.FastSingleAnswer
    assert desc.use_hardware_buffer is True
    assert len(desc.input_indices) == 2
    assert len(desc.output_indices) == 1
    assert len(desc.operations) == 1
    assert desc.operations[0].op_name == "MUL"

    c_src = gen.emit_nnapi_c_source(desc, "HexagonVisionModel")
    assert "ANeuralNetworksModel_create" in c_src
    assert "ANeuralNetworksCompilation_setPreference(compilation_, 0)" in c_src
    assert "ANeuralNetworksExecution_startCompute" in c_src

    c_hdr = gen.emit_nnapi_header("HexagonVisionModel")
    assert "class HexagonVisionModel" in c_hdr
    assert "ANeuralNetworksModel* model_" in c_hdr


def test_phase_290_standalone_edge_runtime():
    # 1. EdgeArenaAllocator test
    arena = EdgeArenaAllocator(512 * 1024)
    assert arena.capacity == 512 * 1024
    assert arena.allocated_bytes == 0
    assert arena.available_bytes == 512 * 1024
    arena.reset()
    assert arena.allocated_bytes == 0

    # 2. CompactEdgeModel Construction
    model = CompactEdgeModel()
    # Weights for Linear projection: [2, 3]
    # Y = X [1, 3] * W^T [2, 3] -> [1, 2]
    W = np.array([
        [2.0, 1.0, -1.0],  # row 0
        [0.0, 3.0,  2.0]   # row 1
    ], dtype=np.float32)

    t_in = model.add_tensor("X", [1, 3], okl.DataType.Float32)
    t_w = model.add_tensor("W", [2, 3], okl.DataType.Float32, weights=W)
    t_lin = model.add_tensor("lin_out", [1, 2], okl.DataType.Float32)
    t_relu = model.add_tensor("relu_out", [1, 2], okl.DataType.Float32)

    model.add_input(t_in)
    model.add_output(t_relu)

    op_linear = CompactEdgeOp()
    op_linear.type = CompactEdgeOpType.Linear
    op_linear.input_tensor_ids = [t_in, t_w]
    op_linear.output_tensor_id = t_lin
    model.add_operation(op_linear)

    op_relu = CompactEdgeOp()
    op_relu.type = CompactEdgeOpType.Relu
    op_relu.input_tensor_ids = [t_lin]
    op_relu.output_tensor_id = t_relu
    model.add_operation(op_relu)

    # 3. Serialization / Deserialization
    serialized = model.serialize()
    assert len(serialized) > 0

    restored_model = CompactEdgeModel.deserialize(serialized)
    assert len(restored_model.tensors) == 4
    assert len(restored_model.operations) == 2
    assert len(restored_model.inputs) == 1
    assert len(restored_model.outputs) == 1

    # 4. Engine Execution with sub-millisecond cold start
    engine = EdgeInferenceEngine(1024 * 1024)
    load_success = engine.load_model(restored_model)
    assert load_success is True
    assert engine.cold_start_time_ms < 5.0, f"Cold start took {engine.cold_start_time_ms} ms"
    assert engine.memory_footprint_bytes == 1024 * 1024

    # Input: X = [1.0, 2.0, 3.0]
    # Row 0: 1*2.0 + 2*1.0 + 3*(-1.0) = 2 + 2 - 3 = 1.0 -> Relu = 1.0
    # Row 1: 1*0.0 + 2*3.0 + 3*2.0 = 0 + 6 + 6 = 12.0 -> Relu = 12.0
    x_input = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    engine.set_input(0, x_input)
    engine.run()

    out = engine.get_output(0)
    assert out.shape == (2,)
    np.testing.assert_allclose(out, [1.0, 12.0], rtol=1e-5, atol=1e-5)
    assert engine.last_inference_time_us > 0.0
