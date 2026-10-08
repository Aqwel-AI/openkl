# OpenKL Post-Launch Roadmap: v1.1.0 & Beyond

**Document Version**: 1.0.0  
**Target Delivery Window**: Q1–Q2 2027  
**Status**: Public Community Roadmap  

---

## 🧭 Strategic Vision

Following the successful GA release of **OpenKL v1.0.0**, the project focuses on expanding hardware acceleration boundaries, distributed scale, deep learning zero-copy bridges, and managed lakehouse integrations.

```mermaid
flowchart LR
    v10["OpenKL v1.0.0 GA\n(Core C++20, Metal, CUDA, Arrow C)"] --> v11["OpenKL v1.1.0\n(Windows DirectX 12, Distributed Shuffle)"]
    v11 --> v12["OpenKL v1.2.0\n(JIT LLVM Fusion, Tensor Cores)"]
    v12 --> v20["OpenKL v2.0.0\n(Autonomous GPU Mesh & Cloud)"]
```

---

## 🎯 High-Priority Roadmap Items for v1.1.0

### 1. Windows Native GPU Acceleration (DirectX 12 / DirectCompute)
- **Goal**: Full GPU parity across macOS, Linux, and Windows.
- **Implementation**:
  - Implement DirectX 12 compute pipeline wrapper in `src/gpu/directx_engine.cpp` alongside Metal and CUDA.
  - HLSL compute shaders for parallel reduction, vectorized elementwise filters, and prefix sums.
  - Direct3D 12 device mapping to unified and dedicated VRAM buffers.

### 2. Multi-GPU Distributed Shuffle & Interconnect (NCCL / UCX)
- **Goal**: Linear scaling of multi-billion row joins across multi-GPU nodes.
- **Implementation**:
  - Point-to-point GPU memory transfers utilizing NVIDIA NVLink and PCIe Gen5 direct DMA.
  - Multi-node shuffle engine built on Arrow Flight SQL and UCX (Unified Communication X).
  - Integration with Ray Core for seamless distributed DataFrame cluster scaling.

### 3. Deep Learning & Tensor Core Co-Processing
- **Goal**: Direct zero-copy tensor interoperability for PyTorch, JAX, and TensorRT.
- **Implementation**:
  - Native DLPack implementation exporting device memory pointers straight into `torch.Tensor` and `jax.Array` without intermediate CPU round-trips.
  - 16-bit floating point (`fp16` and `bf16`) column vectors with Tensor Core WMMA (Warp Matrix Multiply and Accumulate) hardware acceleration for tabular embeddings and semantic search.

### 4. Advanced LLVM JIT Kernel Fusion
- **Goal**: Compile complex multi-stage chained expressions into a single CPU/GPU execution loop.
- **Implementation**:
  - Dynamic expression compilation via LLVM ORC JIT API.
  - Fuse consecutive filters, projections, and mathematical transforms into a single CPU cache-resident loop, eliminating intermediate memory allocations.

### 5. Enterprise Lakehouse & Cloud Catalog Connectors
- **Goal**: First-class managed integration with modern cloud data platforms.
- **Implementation**:
  - Databricks Unity Catalog managed read/write adapter with credential vending.
  - AWS Glue and Apache Polaris bi-directional schema synchronization.
  - S3 Express OneZone high-throughput multi-part columnar streaming.

---

## 🗳 Community Prioritization & RFC Process

Features are prioritized through community feedback. To propose an enhancement or vote on roadmap initiatives:
1. Open an RFC (Request for Comments) in [GitHub Discussions: Ideas](https://github.com/aksel/OpenKL/discussions/categories/ideas).
2. Follow our design template in `.github/ISSUE_TEMPLATE/feature_request.yml`.
3. Join the monthly OpenKL Architecture community sync.
