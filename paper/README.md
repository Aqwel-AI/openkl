# OpenKL: Hardware-Accelerated Columnar Data Engine
## Technical Whitepaper & Reproducibility Artifact

**Paper PDF**: [`paper/openkl_paper.pdf`](openkl_paper.pdf)  
**LaTeX Source**: [`paper/openkl_paper.tex`](openkl_paper.tex)  
**Author**: Aksel Aghajanyan (Aqwel AI Research Group)  
**Date**: October 2026  

---

## Abstract

The Python data ecosystem faces a severe architectural divergence: while Pandas is the universal standard for exploratory data analysis, its architecture suffers from extreme memory bloat (5x–10x physical RAM inflation), single-threaded CPU bottlenecks, and performance collapse during complex analytical workflows. OpenKL is a hardware-accelerated columnar compute engine designed from first principles in C++20, Apple Metal Shading Language (MSL), AVX-512/NEON SIMD, and Python.

OpenKL provides:
1. **Zero-Copy Memory**: 64-byte aligned columnar buffers operating on Unified Memory (`MTLResourceStorageModeShared`) with zero PCIe copies.
2. **SIMD & GPU Vector Kernels**: Bitpacked validity bitmaps, AVX-512 / NEON vectorized filters, and Apple Silicon Metal compute pipelines.
3. **Out-of-Core Spill Engine**: Hybrid Radix SwissTable aggregation with automatic NVMe memory budget spilling.
4. **Unified Multi-Modal Primitives**: In-engine vector embeddings (HNSW/IVF), H3 geospatial indexing, CSR graph PageRank, time-series forecasting, and Apache Arrow C Data / Flight SQL streaming.

---

## How to Reproduce All Paper Benchmarks

We provide a self-contained reproducibility script that reproduces the performance numbers and comparison tables reported in the whitepaper:

### 1. Requirements
Ensure you are in the root OpenKL repository with the built engine:
```bash
# Verify build
./build/openkl_cpp_tests
python3 -c "import openkl as okl; print(okl.backend_info())"
```

### 2. Run Reproducibility Benchmark Suite
```bash
python3 paper/reproduce_benchmarks.py
```

This will run:
- **Benchmark 1**: 10,000,000-row Columnar Filter & Sum Throughput (OpenKL vs Pandas vs Polars)
- **Benchmark 2**: TPC-H SF1 Analytical Query 6 (Discount & Revenue Aggregation)
- **Benchmark 3**: As-Of Financial Join with Millisecond Tolerance Matching
- **Benchmark 4**: Arrow C Data Interface Zero-Copy Bridge Latency (Nanosecond Scale)
- **Benchmark 5**: Out-of-Core Spill Aggregation under Constrained RAM Budget

Results are automatically saved to `paper/reproducibility_report.json` and printed in Markdown table format.

---

## Citation (BibTeX)

```bibtex
@article{aghajanyan2026openkl,
  title={OpenKL: A Hardware-Accelerated Columnar Data Engine with Zero-Copy Apple Silicon Metal JIT, Direct NVMe Streaming, Native AI Vector Analytics, and Arrow Flight SQL Streaming},
  author={Aghajanyan, Aksel},
  journal={Aqwel AI Research Technical Report},
  year={2026},
  url={https://github.com/AkselAghajanyan/openkl}
}
```
