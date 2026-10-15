# OpenKL Custom NumPy: Future Engineering Tasks & Specification

This file serves as a root pointer to the comprehensive future roadmap for OpenKL's custom NumPy, Tensor Cores, Quantization, and Autograd engine.

👉 **Complete Detailed Specification & Deliverables Table: [docs/FUTURE_CUSTOM_NUMPY_TASKS.md](docs/FUTURE_CUSTOM_NUMPY_TASKS.md)**

---

## 📋 High-Level Summary Table of Future Tasks

| Task ID | Phase | Milestone / Feature | Target Module | Complexity | Priority | Hardware Target |
| :--- | :---: | :--- | :--- | :---: | :---: | :--- |
| **TSK-164** | **164** | **`bfloat16` (`bf16`) Primitive Format** | `include/openkl/types.hpp`, `ndarray.cpp` | Medium | 🔴 High | CPU (ARM/x86), Metal |
| **TSK-165** | **165** | **BFloat16 Vector Math & Conversions** | `src/core/ndarray.cpp` | Medium | 🔴 High | CPU SIMD, Metal |
| **TSK-166** | **166** | **PyTorch `torch.bfloat16` DLPack Exchange** | `src/core/dlpack.cpp` | Low | 🔴 High | PyTorch Interop |
| **TSK-167** | **167** | **Packed 4-Bit (INT4) Weight Storage** | `include/openkl/quant.hpp`, `ndarray.cpp` | High | 🟡 Medium | Apple Silicon, CUDA |
| **TSK-168** | **168** | **Microscaling FP8 Formats (E4M3 / E5M2)** | `include/openkl/fp8.hpp` | High | 🟡 Medium | Modern GPU / CPU |
| **TSK-169** | **169** | **Dynamic Streaming Dequantization** | `src/core/ndarray.cpp` | High | 🟡 Medium | SIMD, Metal |
| **TSK-171** | **171** | **Apple AMX Matrix Coprocessor Kernels** | `src/metal/amx_engine.s` / `.mm` | Very High | 🔴 High | Apple M-Series (AMX) |
| **TSK-172** | **172** | **NVIDIA CUDA WMMA Tensor Cores** | `src/cuda/wmma_kernels.cu` | High | 🔴 High | NVIDIA RTX/A100/H100 |
| **TSK-173** | **173** | **Fused Multiply-Add (FMA) Register Tiling**| `src/core/linalg.cpp` | Medium | 🟡 Medium | ARM NEON, AVX2/512 |
| **TSK-174** | **174** | **Cache-Oblivious Morton (Z-Order) Tiling** | `src/core/linalg.cpp` | Medium | 🟢 Low | CPU All |
| **TSK-175** | **175** | **Quantized GEMM (`Q-GEMM`) Engine** | `src/core/linalg.cpp` | High | 🟡 Medium | ARM DotProd, CUDA DP4A |
| **TSK-176** | **176** | **Asynchronous Double-Buffered GEMM** | `src/metal/metal_engine.mm` | Medium | 🟡 Medium | Metal, CUDA |
| **TSK-177** | **177** | **Batched Randomized SVD & Fast PCA** | `src/core/linalg.cpp` | Medium | 🟢 Low | Accelerate, CUDA |
| **TSK-178** | **178** | **High-Performance Image-to-Col (`im2col`)** | `src/core/ndarray.cpp` | Medium | 🟡 Medium | SIMD, GPU |
| **TSK-179** | **179** | **Arbitrary Rank Tensor Contraction Engine**| `src/core/linalg.cpp` | High | 🟡 Medium | CPU, GPU |
| **TSK-180** | **180** | **Fused Activation GEMMs (ReLU/GELU/SiLU)** | `src/core/linalg.cpp`, `metal` | Medium | 🔴 High | CPU SIMD, Metal, CUDA |
| **TSK-181** | **181** | **Compressed Multi-Array `.npz` Archives** | `python/openkl/numpy/` | Medium | 🟡 Medium | Disk Storage |
| **TSK-186** | **186** | **Zero-Copy Scientific HDF5 Connector** | `src/core/io_hdf5.cpp` | Medium | 🟢 Low | Disk Storage |
| **TSK-188** | **188** | **SIMD Zstandard (Zstd) Array Compression**| `src/core/codec.cpp` | Medium | 🟢 Low | Storage & Network |
| **TSK-190** | **190** | **HuggingFace `safetensors` Reader/Writer** | `src/core/io_safetensors.cpp` | Medium | 🔴 High | Storage & Weights |
| **TSK-201** | **201** | **PyTorch `autograd.Function` Integration** | `python/openkl/torch_interop.py` | High | 🔴 High | PyTorch Runtime |
| **TSK-202** | **202** | **Native Reverse-Mode Automatic Diff (Autograd)**| `src/core/autograd/` | Very High | 🔴 High | CPU, Metal, CUDA |
| **TSK-203** | **203** | **Differentiable Loss Functions** | `python/openkl/numpy/losses.py` | Medium | 🟡 Medium | Hardware Backends |
| **TSK-204** | **204** | **Hardware Optimizers (AdamW, Lion, SGD)** | `src/core/optimizers.cpp` | Medium | 🟡 Medium | SIMD, Metal, CUDA |
| **TSK-211** | **211** | **`NDArrayMesh` & SPMD Device Topologies** | `src/core/mesh.cpp` | Very High | 🟡 Medium | Multi-GPU / Cluster |
| **TSK-212** | **212** | **NCCL & UCX Inter-Device Communication** | `src/core/nccl_bridge.cpp` | Very High | 🔴 High | NVLink, PCIe, RoCE |
| **TSK-213** | **213** | **Distributed Tensor Parallelism (Megatron)** | `src/distributed/tensor_parallel.cpp` | Very High | 🟡 Medium | Multi-GPU |
| **TSK-226** | **226** | **WebAssembly (Wasm 2.0) SIMD128 Engine** | `src/wasm/wasm_engine.cpp` | High | 🟢 Low | Web Browsers |
| **TSK-227** | **227** | **In-Browser WebGPU (WGSL) Shaders** | `src/wasm/wgsl_shaders.cpp` | High | 🟢 Low | Web Browsers (WebGPU) |

See **[docs/FUTURE_CUSTOM_NUMPY_TASKS.md](docs/FUTURE_CUSTOM_NUMPY_TASKS.md)** for detailed phase specifications, mathematical formulations, and engineering architecture.
