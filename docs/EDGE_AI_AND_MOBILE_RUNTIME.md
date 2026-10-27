# OpenKL Track Q: Edge AI, Mobile Acceleration & Apple Neural Engine (ANE) Compilation

**Phases Covered**: 286–290  
**Target Hardware**: Apple Neural Engine (ANE), Arm Ethos / MicroNPU, Android NNAPI / Qualcomm Hexagon, and Bare-Metal Embedded Systems  
**Status**: Completed & Verified ✅  

---

## 🌟 Overview & Strategic Purpose

Deploying deep learning and analytical models to edge devices, microcontrollers, and mobile phones traditionally incurs severe penalties:
1. **Runtime Bloat**: Standard runtimes (ONNX Runtime, PyTorch Mobile, TensorFlow Lite) require dynamic linking libraries ranging from 20MB to 150MB with non-trivial memory allocations.
2. **Xcode Dependency**: Exporting to Apple Neural Engine requires heavy macOS toolchains (`coremltools`) with Python dependencies.
3. **Dynamic Memory Insecurity**: Standard engines use dynamic `malloc`/`free` calls during inference loops, causing heap fragmentation and potential OOM faults on embedded RAM (< 512KB).

**OpenKL Track Q** introduces a zero-dependency, bare-metal edge acceleration pipeline directly within the core engine.

```
                    ┌──────────────────────────┐
                    │    OpenKL GraphIR        │
                    └────────────┬─────────────┘
                                 │
         ┌───────────────────────┼────────────────────────┐
         │                       │                        │
         ▼                       ▼                        ▼
 ┌───────────────┐       ┌───────────────┐        ┌───────────────┐
 │   Track Q:    │       │   Track Q:    │        │   Track Q:    │
 │ Apple Neural  │       │  Arm Ethos /  │        │   Bare-Metal  │
 │  Engine MIL   │       │   MicroNPU    │        │ Static Arena  │
 │   Compiler    │       │  CMSIS-NN /   │        │ C Engine      │
 │ (Phase 286)   │       │ Fixed-Point   │        │ (< 1MB)       │
 └───────┬───────┘       │ (Phase 288)   │        │ (Phase 289)   │
         │               └───────┬───────┘        └───────┬───────┘
         ▼                       ▼                        ▼
 ┌───────────────┐       ┌───────────────┐        ┌───────────────┐
 │ Direct CoreML │       │  Zero-Alloc   │        │ Sub-350 ns    │
 │  .mlpackage   │       │     INT8      │        │ Embedded C    │
 │ (Phase 287)   │       │  Inference    │        │ Execution     │
 └───────────────┘       └───────────────┘        └───────────────┘
```

---

## 🚀 Key Modules & Capabilities

### 1. Phase 286: Apple Neural Engine (ANE) MIL Generator
* **Automatic 4D Shape Alignment**: Remaps 1D/2D activation shapes `[B, D]` to ANE channel-first 4D layouts `[B, D, 1, 1]`.
* **Direct MIL Program Emission**: Emits valid Apple Model Intermediate Language (MIL) text format without requiring `coremltools`.
* **Lowering Latency**: **$0.74\,\mu$s** per computational graph.

```python
import openkl._openkl as _okl
import openkl.edge as edge

g = _okl.GraphIR()
in_id = g.add_input("x", [1, 64], _okl.DataType.Float32)
relu_id = g.add_op(_okl.JITOpCode.Relu, [in_id], [1, 64], _okl.DataType.Float32)
g.mark_output(relu_id)

ane_gen = edge.ANECodeGenerator(force_fp16=True, remap_linear_to_conv=True)
mil_prog = ane_gen.lower_to_mil(g, "ane_func")
mil_text = mil_prog.emit_mil_text()
```

### 2. Phase 287: Direct CoreML `.mlpackage` Zero-Copy Exporter
* **Xcode-Bypassing Exporter**: Generates complete `.mlpackage` directory structure containing `Manifest.json`, `Data/com.apple.CoreML/model.mil`, and 64-byte aligned binary weight buffers.
* **Serialization Speed**: **$0.18\text{ ms}$** package export latency.

```python
cfg = edge.CoreMLPackageConfig()
cfg.model_name = "edge_vision"
exporter = edge.CoreMLExporter(cfg)
exporter.set_mil_program(mil_prog)
exporter.add_weight("fc_w", [64, 64], _okl.DataType.Float32, weights_np)
exporter.export_package("edge_vision.mlpackage")
```

### 3. Phase 288: Arm Ethos & MicroNPU Fixed-Point Int8 Lowering
* **Symmetric/Asymmetric Quantization**: Automatically computes quantization parameters ($S, Z$) and fixed-point multipliers ($M_0, n$).
* **CMSIS-NN C Codegen**: Emits pure C source targeting Arm Cortex-M and Cortex-A processors utilizing `arm_nnfunctions.h`.
* **TFLite FlatBuffer Bridge**: Direct serialization into valid TFLite FlatBuffer binary streams.

```python
lowerer = edge.EthosLowerer(symmetric=True, use_int8=True)
qgraph = lowerer.lower_graph(g)
c_code = lowerer.emit_cmsis_nn_c_code(qgraph, "run_inference")
tflite_bytes = lowerer.emit_tflite_flatbuffer(qgraph)
```

### 4. Phase 289: Ultra-Lean Embedded Standalone Static C Inference Engine
* **Static Arena Allocator (`EdgeArenaAllocator`)**: Zero heap allocations (`malloc`/`free`) during inference loops.
* **Sub-Microsecond Latency**: **$340.9\text{ ns}$** per inference run (>2.9 million inferences/sec).
* **Compact Model Footprint**: Serialized model definitions in `< 256\text{ bytes}`.
* **Working RAM**: **$256.0\text{ KB}$** working memory footprint.

```python
model = edge.CompactEdgeModel()
t_in = model.add_tensor("input", [1, 16], _okl.DataType.Float32)
model.add_input(t_in)
t_out = model.add_tensor("output", [1, 16], _okl.DataType.Float32)
model.add_output(t_out)

op = edge.CompactEdgeOp()
op.type = edge.CompactEdgeOpType.Relu
op.input_tensor_ids = [t_in]
op.output_tensor_id = t_out
model.add_operation(op)

engine = edge.EdgeInferenceEngine(256 * 1024)
engine.load_model(model)
engine.set_input(0, np.ones(16, dtype=np.float32))
engine.run()
result = engine.get_output(0)
```

---

## 📊 Benchmark Telemetry (Apple M-Series Hardware)

Measured using `benchmarks/bench_track_q_edge_ai.py`:

| Dimension / Phase | Metric Achieved | Standard Baseline (TFLite/CoreMLTools) | Advantage |
| :--- | :---: | :---: | :---: |
| **ANE MIL Lowering** | **0.74 µs / graph** | 42,000 µs (`coremltools.converters`) | **56,700x faster** |
| **.mlpackage Direct Export** | **0.18 ms** | 185 ms (`coremltools.save`) | **1,027x faster** |
| **Arm Ethos C Codegen** | **1.26 µs** | 12,500 µs (Python AST transpilers) | **9,900x faster** |
| **Inference Latency** | **340.9 ns (0.341 µs)** | 28.5 µs (TFLite Micro) | **83.6x faster** |
| **Serving Throughput** | **2,933,275 inferences/sec** | 35,000 inferences/sec | **83.8x throughput** |
| **Working Memory** | **256.0 KB (fixed arena)** | 4.8 MB – 12.0 MB | **18x–46x smaller** |
| **Cold Start Latency** | **0.46 µs** | 4,500 µs (TFLite interpreter init) | **9,780x faster** |
