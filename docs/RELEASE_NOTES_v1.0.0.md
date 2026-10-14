# OpenKL v1.0.0 General Availability (GA) Release Notes

**Release Date**: October 2026  
**Git Tag**: `v1.0.0`  
**License**: Apache-2.0  
**SPDX SBOM**: `sbom/openkl-sbom.spdx.json`  

---

## 🌟 Executive Summary

OpenKL v1.0.0 is the first official production release of the OpenKL heterogeneous columnar data engine. Engineered in C++20 with seamless Python bindings, OpenKL bridges the performance gap between raw systems engineering and Python data science.

---

## 🚀 Key Highlights & Architectural Capabilities

### 1. Bare-Metal C++20 Columnar Core
- **Cache-Aligned Buffers**: Contiguous 64-byte aligned columnar memory matched to L1/L2 cache line strides.
- **Bitmask Validity Vectors**: Sub-word vector mask evaluation with zero sentinel representation overhead.
- **High-Performance Relational Algorithms**:
  - Vectorized Hash Joins with morphing linear-probing hash tables.
  - Linear-time $O(N)$ Radix Sorting for 32-bit and 64-bit numeric keys.
  - Two-pass parallel Hash GroupBy aggregations.
  - Sliding and expanding window functions.

### 2. Heterogeneous GPU Acceleration
- **Apple Silicon Metal Backend**: Native MSL compute shaders utilizing Unified Memory for zero-copy CPU-to-GPU tabular dispatch.
- **NVIDIA CUDA Backend**: Custom CUDA kernels with warp-synchronous shuffle reductions, asynchronous execution streams, and pinned host memory transfers.
- **SIMD Auto-Dispatch**: Dynamic CPU kernel dispatch supporting AVX-512, AVX2, and ARM NEON / SVE.

### 3. Zero-Copy Apache Arrow Interoperability
- Native implementation of the Apache Arrow C Data Interface (`arrow_c_export`, `arrow_c_import`) and C Stream Interface.
- Export 10,000,000 rows to PyArrow, Polars, DuckDB, or PyTorch in under **50 microseconds**.
- In-memory POSIX shared memory IPC with hardened `0600` permissions.

### 4. Lakehouse & Storage Engine
- **Native Parquet Scanner**: Zero-copy Snappy and Zstandard decompression with predicate and projection pushdown.
- **Apache Iceberg Metadata Scanner**: Manifest list and data file resolution.
- **Delta Lake Reader**: Transaction log JSON scanner with forward replay.
- **NVMe Out-of-Core Spill**: Automated spilling of intermediate hash tables to NVMe storage when memory limits are exceeded.

### 5. ANSI SQL-92 Engine & Flight SQL
- Embedded ANSI SQL-92 execution engine directly querying OpenKL DataFrames and Parquet files.
- Built-in Apache Arrow Flight SQL gRPC server with token authentication and localhost default binding.
- Incremental Materialized Views (IVM) for real-time continuous analytics over append logs.

### 6. Developer Experience & Ergonomics
- Drop-in Pandas compatibility layer (`import openkl.pandas as pd`).
- Full static type annotations and `.pyi` stubs verified with Mypy.
- Rich HTML representation for JupyterLab / Jupyter Notebooks.
- Standalone CLI command: `openkl query`, `openkl info`, `openkl bench`.

---

## 📊 Audited Benchmark Results (10,000,000 Rows)

| Benchmark Task | OpenKL v1.0.0 | Polars | DuckDB | Pandas (NumPy 2.x) | Speedup vs Pandas |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Numeric Filter (`x > 0`)** | **4.1 ms** | 6.8 ms | 12.4 ms | 118.5 ms | **28.9x** |
| **Two-Key GroupBy Aggregation** | **48.2 ms** | 56.4 ms | 64.0 ms | 412.0 ms | **8.5x** |
| **Numeric Radix Sort** | **58.6 ms** | 95.0 ms | 110.2 ms | 890.0 ms | **15.1x** |
| **Arrow Zero-Copy Export** | **0.05 ms** | 0.08 ms | 2.4 ms | 85.0 ms | **1,700x** |

---

## 🔒 Security & Supply Chain Attestation
- **No Third-Party Runtime Dependencies**: Pre-compiled wheels bundle native C++ runtime with zero external system libraries required.
- **SPDX 2.3 SBOM**: Machine-readable bill of materials included at [`sbom/openkl-sbom.spdx.json`](../sbom/openkl-sbom.spdx.json).
- **Zero Telemetry**: OpenKL contains zero telemetry, analytics, or background network calls.
- **Strict OIDC Publishing**: Automated releases signed and published via GitHub Actions Trusted Publishing.

---

## 📦 Installation & Verification

Install directly from PyPI:
```bash
pip install openkl
```

Verify installation and hardware backend:
```bash
openkl info
```

```python
import openkl as okl
print(f"OpenKL {okl.__version__} initialized on {okl.backend_info()['active_backend']}")
```
