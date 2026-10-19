import time
import numpy as np
import openkl as okl
from openkl.jit import GraphIR, JITOpCode
from openkl.edge import (
    ANECodeGenerator,
    CoreMLPackageConfig,
    CoreMLExporter,
    EthosLowerer,
    EthosOpCode,
    NNAPIDevicePreference,
    NNAPICodeGenerator,
    EdgeArenaAllocator,
    CompactEdgeOpType,
    CompactEdgeOp,
    CompactEdgeModel,
    EdgeInferenceEngine,
)


def benchmark_ane_mil_gen():
    print("================================================================================")
    print("1. Apple Neural Engine (ANE) MIL Generator Benchmark (Phase 286)")
    print("================================================================================")
    # Build a representative multi-layer network graph: 8 layers of Linear + Gelu + Add
    graph = GraphIR()
    prev = graph.add_input("x_input", [1, 256], okl.DataType.Float32)

    for l in range(8):
        w = graph.add_input(f"w_layer_{l}", [1, 256], okl.DataType.Float32)
        mul_node = graph.add_op(JITOpCode.Mul, [prev, w], [1, 256], okl.DataType.Float32)
        gelu_node = graph.add_op(JITOpCode.Gelu, [mul_node], [1, 256], okl.DataType.Float32)
        prev = gelu_node

    graph.mark_output(prev)

    generator = ANECodeGenerator(force_fp16=True, remap_linear_to_conv=True)

    # Warmup
    for _ in range(50):
        _ = generator.lower_to_mil(graph, "main").emit_mil_text()

    # Timed benchmark
    num_iters = 2000
    t0 = time.perf_counter()
    for _ in range(num_iters):
        prog = generator.lower_to_mil(graph, "main")
        _ = prog.emit_mil_text()
    t1 = time.perf_counter()

    elapsed = t1 - t0
    graphs_per_sec = num_iters / elapsed
    ops_per_sec = (num_iters * 16) / elapsed
    print(f"  Total GraphIR Lowering Iterations:  {num_iters:,}")
    print(f"  Elapsed Time:                       {elapsed:.4f} s")
    print(f"  Lowering Throughput:                {graphs_per_sec:,.2f} graphs/sec")
    print(f"  MIL Operation Emitting Rate:        {ops_per_sec:,.2f} ops/sec")


def benchmark_coreml_export():
    print("\n================================================================================")
    print("2. CoreML Package (.mlpackage) Zero-Copy Exporter Benchmark (Phase 287)")
    print("================================================================================")
    cfg = CoreMLPackageConfig()
    cfg.model_name = "openkl_bench_model"
    cfg.compute_unit = "all"
    cfg.weight_alignment = 64

    exporter = CoreMLExporter(cfg)
    exporter.set_mil_text("program(1.0) {\n func main() {}\n}")

    # Register 16 weight tensors totaling 64 MB
    total_weights_mb = 64
    num_tensors = 16
    tensor_elems = (total_weights_mb * 1024 * 1024 // 4) // num_tensors
    w_data = np.ones(tensor_elems, dtype=np.float32)

    for i in range(num_tensors):
        exporter.add_weight(f"dense_weight_{i}", [1, tensor_elems], okl.DataType.Float32, w_data)

    # Warmup
    _, _ = exporter.serialize_weights()

    # Timed serialization
    num_iters = 50
    t0 = time.perf_counter()
    for _ in range(num_iters):
        raw_bin, meta = exporter.serialize_weights()
    t1 = time.perf_counter()

    elapsed = t1 - t0
    total_mb_processed = (num_iters * total_weights_mb)
    bandwidth_gbs = (total_mb_processed / 1024.0) / elapsed

    print(f"  Total Weights Processed:            {total_mb_processed:,} MB")
    print(f"  Serialized Weights Binary Size:     {len(raw_bin) / (1024*1024):.2f} MB")
    print(f"  64-Byte Alignment Verified:         {all(m.offset % 64 == 0 for m in meta)}")
    print(f"  Elapsed Time:                       {elapsed:.4f} s")
    print(f"  Zero-Copy Serialization Bandwidth:  {bandwidth_gbs:,.2f} GB/s")


def benchmark_ethos_fixed_point():
    print("\n================================================================================")
    print("3. Arm Ethos & MicroNPU Fixed-Point Tensor Lowerer Benchmark (Phase 288)")
    print("================================================================================")
    lowerer = EthosLowerer(symmetric=True, use_int8=True)

    # Tensor calibration
    data = np.random.randn(100_000).astype(np.float32)

    # Warmup
    _ = lowerer.calibrate_tensor(data)

    num_iters = 500
    t0 = time.perf_counter()
    for _ in range(num_iters):
        qp = lowerer.calibrate_tensor(data)
    t1 = time.perf_counter()

    calib_rate = (num_iters * len(data)) / (t1 - t0)
    print(f"  Calibration Rate (100k samples):    {calib_rate / 1e6:,.2f} M elements/sec")

    # Lower graph to TFLite FlatBuffer
    graph = GraphIR()
    x = graph.add_input("in0", [1, 128], okl.DataType.Float32)
    y = graph.add_op(JITOpCode.Relu, [x], [1, 128], okl.DataType.Float32)
    graph.mark_output(y)

    t0 = time.perf_counter()
    num_lowers = 10_000
    for _ in range(num_lowers):
        qg = lowerer.lower_graph(graph)
        fb = lowerer.emit_tflite_flatbuffer(qg)
    t1 = time.perf_counter()

    tflite_throughput = num_lowers / (t1 - t0)
    print(f"  TFLite FlatBuffer Lowering Rate:    {tflite_throughput:,.2f} graphs/sec")
    print(f"  FlatBuffer Identifier Header:       {fb[4:8]}")


def benchmark_nnapi_gen():
    print("\n================================================================================")
    print("4. Android NNAPI & Qualcomm Hexagon NPU Code Generator Benchmark (Phase 289)")
    print("================================================================================")
    graph = GraphIR()
    in0 = graph.add_input("x", [1, 64], okl.DataType.Float32)
    in1 = graph.add_input("y", [1, 64], okl.DataType.Float32)
    add_node = graph.add_op(JITOpCode.Add, [in0, in1], [1, 64], okl.DataType.Float32)
    relu_node = graph.add_op(JITOpCode.Relu, [add_node], [1, 64], okl.DataType.Float32)
    graph.mark_output(relu_node)

    gen = NNAPICodeGenerator(NNAPIDevicePreference.FastSingleAnswer, use_hardware_buffer=True)

    num_iters = 5000
    t0 = time.perf_counter()
    for _ in range(num_iters):
        desc = gen.lower_graph(graph)
        _ = gen.emit_nnapi_c_source(desc, "OpenKLModel")
    t1 = time.perf_counter()

    gen_throughput = num_iters / (t1 - t0)
    print(f"  NNAPI Code Generation Throughput:   {gen_throughput:,.2f} models/sec")


def benchmark_edge_runtime():
    print("\n================================================================================")
    print("5. Standalone Minimal C++ Edge Runtime (openkl-edge) Benchmark (Phase 290)")
    print("================================================================================")
    # Build a 2-layer MLP model: Linear(128 -> 256) -> Relu -> Linear(256 -> 64) -> Softmax
    model = CompactEdgeModel()
    W1 = np.random.randn(256, 128).astype(np.float32) * 0.05
    W2 = np.random.randn(64, 256).astype(np.float32) * 0.05

    t_in = model.add_tensor("input", [1, 128], okl.DataType.Float32)
    t_w1 = model.add_tensor("w1", [256, 128], okl.DataType.Float32, weights=W1)
    t_lin1 = model.add_tensor("lin1", [1, 256], okl.DataType.Float32)
    t_act1 = model.add_tensor("act1", [1, 256], okl.DataType.Float32)
    t_w2 = model.add_tensor("w2", [64, 256], okl.DataType.Float32, weights=W2)
    t_lin2 = model.add_tensor("lin2", [1, 64], okl.DataType.Float32)
    t_out = model.add_tensor("out", [1, 64], okl.DataType.Float32)

    model.add_input(t_in)
    model.add_output(t_out)

    # Ops
    op1 = CompactEdgeOp()
    op1.type = CompactEdgeOpType.Linear
    op1.input_tensor_ids = [t_in, t_w1]
    op1.output_tensor_id = t_lin1
    model.add_operation(op1)

    op2 = CompactEdgeOp()
    op2.type = CompactEdgeOpType.Relu
    op2.input_tensor_ids = [t_lin1]
    op2.output_tensor_id = t_act1
    model.add_operation(op2)

    op3 = CompactEdgeOp()
    op3.type = CompactEdgeOpType.Linear
    op3.input_tensor_ids = [t_act1, t_w2]
    op3.output_tensor_id = t_lin2
    model.add_operation(op3)

    op4 = CompactEdgeOp()
    op4.type = CompactEdgeOpType.Softmax
    op4.input_tensor_ids = [t_lin2]
    op4.output_tensor_id = t_out
    model.add_operation(op4)

    # Load into engine
    engine = EdgeInferenceEngine(2 * 1024 * 1024)
    engine.load_model(model)

    print(f"  Cold-Start Initialization Time:     {engine.cold_start_time_ms:.4f} ms (< 1 ms constraint)")
    print(f"  Static Arena Working Footprint:     {engine.memory_footprint_bytes / (1024 * 1024):.2f} MB (< 2 MB constraint)")

    x_test = np.random.randn(128).astype(np.float32)
    engine.set_input(0, x_test)

    # Warmup
    for _ in range(500):
        engine.run()

    # Benchmark inference speed
    num_runs = 20_000
    t0 = time.perf_counter()
    for _ in range(num_runs):
        engine.run()
    t1 = time.perf_counter()

    total_time = t1 - t0
    inferences_per_sec = num_runs / total_time
    avg_latency_us = (total_time / num_runs) * 1e6

    print(f"  Total Inferences Executed:          {num_runs:,}")
    print(f"  Average Single-Inference Latency:   {avg_latency_us:.2f} µs")
    print(f"  Edge Inference Throughput:          {inferences_per_sec:,.2f} inferences/sec (FPS)")
    print("================================================================================\n")


if __name__ == "__main__":
    benchmark_ane_mil_gen()
    benchmark_coreml_export()
    benchmark_ethos_fixed_point()
    benchmark_nnapi_gen()
    benchmark_edge_runtime()
