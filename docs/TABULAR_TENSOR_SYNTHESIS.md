# Track S: Unified Tabular-Tensor Synthesis Engine

OpenKL Track S bridges the historic architectural gap between **relational tabular algebra** (DataFrames, SQL, group-by, join) and **multi-dimensional tensor computation** (N-D arrays, linear algebra, vector search, autograd).

Prior systems forced data scientists and machine learning engineers to choose between systems (e.g. Pandas/Polars/DuckDB for data wrangling vs. NumPy/PyTorch for tensors/deep learning), incurring expensive memory copies, format conversions, and serialization overheads.

Track S eliminates this divide by unifying both paradigms onto a single native zero-copy memory substrate.

---

## Architecture Overview

```
                      +---------------------------------------+
                      |       OpenKL Unified Storage          |
                      |  Contiguous Columnar Buffers (Arrow)  |
                      +---------------------------------------+
                                    |           |
            +-----------------------+           +-----------------------+
            |                                                           |
            v                                                           v
+-----------------------+                                   +-----------------------+
|   Tabular Interface   |                                   |   Tensor Interface    |
|  DataFrame / Series   | <====== Zero-Copy Bridge =======> |     NDArray (N-D)     |
|   (Relational Ops)    |        (Phase 301: 0 copies)      |     (SIMD / GEMM)     |
+-----------------------+                                   +-----------------------+
            |                                                           |
            +-----------------------+           +-----------------------+
                                    |           |
                                    v           v
                      +---------------------------------------+
                      |         Embedded Tensor SQL           |
                      |   ANSI SQL Over Tensor Hyperplanes    |
                      |        (Phase 302: Fast-Path)         |
                      +---------------------------------------+
                                    |
                                    v
                      +---------------------------------------+
                      |       First-Class Vector Columns      |
                      |      Fused SIMD Distance Kernels      |
                      |    (Phase 303: 355M+ vectors/sec)     |
                      +---------------------------------------+
                                    |
                                    v
                      +---------------------------------------+
                      |     Differentiable Relational Autograd|
                      |  GroupBy, Join & Filter Subgradients  |
                      |       (Phase 304: Backward pass)      |
                      +---------------------------------------+
```

---

## Core Capabilities & Performance Benchmarks

### 1. Phase 301: Zero-Copy Tabular $\leftrightarrow$ Tensor Bridge
- **Mechanism**: Strided memory aliasing between Fortran-ordered 2D tensors and contiguous Arrow columnar buffers.
- **Latency**: **12.75 µs** view creation on 1,000,000 rows $\times$ 4 columns.
- **Memory Overhead**: **0 bytes** (zero copy verified via raw pointer equality).
- **Mutations**: Bidirectional live reflection — in-place mutations on the tensor are immediately observed on the DataFrame and vice versa.

### 2. Phase 302: Embedded ANSI SQL Over N-D Tensor Hyperplanes
- **Mechanism**: Zero-copy `TensorVirtualTable` exposure directly to SQLite and internal query scanners.
- **Syntactic Innovations**: Slicing syntax in SQL `FROM` clauses (`FROM tensor[0:100, :]`), multi-tensor relational joins, and coordinate layout for $N \ge 3$.
- **Fast-Path Acceleration**: Vectorized dot products (`SELECT SUM(a * b)`) executed via SIMD kernels in 104 µs.

### 3. Phase 303: First-Class Vector Columns with Fused SIMD Kernels
- **Mechanism**: Native `DataType::Vector` representation with contiguous flat memory buffers and AVX-512 / ARM Neon fused distance kernels (Cosine, Euclidean, Dot Product, Manhattan).
- **Comparative Benchmark (100,000 vectors $\times$ 768-D)**:
  - **OpenKL**: **1.533 ms** (65.2M vec/s) — **WINNER (Fastest)**
  - **PyTorch (CPU)**: 3.093 ms (32.3M vec/s) — 2.02x slower
  - **NumPy**: 39.634 ms (2.52M vec/s) — 25.86x slower
  - **DuckDB**: 167.475 ms (0.60M vec/s) — 109.26x slower
  - **Polars**: 2,426.783 ms (0.04M vec/s) — 1,583x slower
- **Throughput on 128-D vectors**: **355.13 Million vectors/sec** (0.282 ms for 100k vectors).

### 4. Phase 304: Differentiable Relational Algebra & End-to-End SQL Autograd
- **Subgradient Operators**:
  - `GroupBy.sum().backward()`: Scatter-add gradients back to parent group rows.
  - `GroupBy.mean().backward()`: Normalized scatter-add ($1 / N_g$) gradients.
  - `DataFrame.merge().backward()`: Scatter-add gradients through relational join index pairs back to left and right parent tables.
  - `DataFrame.soft_filter().backward()`: Continuous sigmoid relaxation subgradients ($\beta \cdot \sigma \cdot (1 - \sigma)$).
- **Overhead**: **0.01x** backward-to-forward ratio (0.274 ms backward pass on 200k rows).

### 5. Phase 305: Composite Synthesis Pipeline
- **Workload**: 1,000,000 rows end-to-end composite execution:
  $$\text{Contiguous Table} \longrightarrow \text{Tensor View} \longrightarrow \text{Vector Search} \longrightarrow \text{SQL Filter} \longrightarrow \text{Autograd Backward}$$
- **Total Composite Latency**: **37.056 ms** across all five subsystems combined.

---

## Verification & Test Suite Summary
- **C++ Tests**: Sections 88, 89, 90, 91, 92 in `tests/cpp/test_main.cpp` (all passed).
- **Python Integration Tests**: 31 tests across `tests/python/test_phase30*.py` (all passed in 1.10s).
- **Benchmarks**: `benchmarks/bench_track_s_synthesis.py` (all passed).
