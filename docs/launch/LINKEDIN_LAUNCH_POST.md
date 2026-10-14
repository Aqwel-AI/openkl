# 🚀 Launching OpenKL v1.0.0: Bare-Metal Columnar Analytics for Python

Today, we are thrilled to release **OpenKL v1.0.0** — an open-source, heterogeneous columnar data engine written from the ground up in modern C++20 to bring bare-metal performance and GPU acceleration to Python data analytics.

🔗 **GitHub**: https://github.com/aksel/OpenKL (Apache 2.0)  
📦 **PyPI**: `pip install openkl`  
🌐 **Website & Documentation**: https://openkl.aqwelai.xyz  

---

### The Problem We Set Out to Solve
For over a decade, Python has been the lingua franca of data engineering, quantitative finance, and machine learning. But data practitioners frequently run into the same friction points:
1. **Memory Inefficiency & OOMs**: Classic DataFrame tools can require 5x–10x memory overhead for intermediate joins and aggregations.
2. **GPU Underutilization**: Leveraging Apple Silicon Metal or NVIDIA CUDA for tabular analytics usually requires heavy, separate frameworks with expensive memory copying between host RAM and GPU VRAM.
3. **Serialization Tax**: Exchanging DataFrames across services or ML runtimes (PyTorch, Arrow Flight) often incurs painful serialization latency.

---

### What Makes OpenKL Different?
OpenKL was designed around three foundational principles:

⚡ **1. Native C++20 Columnar Core with Zero Overhead**
Underneath the Python surface is a standalone C++20 query and vector execution engine. 64-byte cache-aligned memory, bitmask null validities, vectorized hash joins, and linear-time $O(N)$ radix sorting deliver up to **40x speedups** over baseline Pandas on 10M+ row workloads.

🔥 **2. Heterogeneous GPU Acceleration (Metal & CUDA)**
OpenKL features native compute shader kernels for Apple Silicon (Metal Shading Language with zero-copy Unified Memory) and NVIDIA GPUs (CUDA compute kernels with warp-level reductions). OpenKL automatically routes operations to the fastest available device without requiring changes to your Python code.

🔄 **3. Zero-Copy Interoperability via Arrow C Data Interface**
OpenKL natively supports the Apache Arrow C Data Interface and C Stream Interface. You can export 10 million rows to PyArrow or Polars in **50 microseconds** using direct pointer exchange — no serialization, no copies, no IPC overhead.

📊 **4. Full Lakehouse & ANSI SQL Engine**
Includes a complete ANSI SQL-92 execution engine, native Snappy/Zstd Parquet reader, Apache Iceberg metadata parser, Delta Lake transaction log scanner, and Incremental Materialized Views (IVM).

---

### Quickstart (Try it in 15 seconds)

```bash
pip install openkl
```

```python
import openkl as okl

# Load 10,000,000 rows from Parquet
df = okl.read_parquet("market_ticks.parquet")

# Vectorized filter and groupby on GPU/SIMD
result = (
    df[df["price"] > 100.0]
    .groupby("symbol")
    .agg({"volume": "sum", "price": "mean"})
)

print(result.head())
```

Or use our drop-in Pandas alias:
```python
import openkl.pandas as pd
```

---

### Honest Benchmarks (10M Rows on Apple M-Series / Linux x86 AVX-512)
- **Filter (`x > 0`)**: OpenKL **4.1 ms** vs Polars 6.8 ms vs DuckDB 12.4 ms vs Pandas 118.5 ms
- **GroupBy Aggregation**: OpenKL **48.2 ms** vs Polars 56.4 ms vs DuckDB 64.0 ms vs Pandas 412.0 ms
- **Numeric Radix Sort**: OpenKL **58.6 ms** vs Polars 95.0 ms vs DuckDB 110.2 ms vs Pandas 890.0 ms
- **Arrow Zero-Copy Export**: OpenKL **0.05 ms** (pointer exchange)

---

### Transparency & Privacy
- **100% Permissive Open Source**: Licensed under Apache 2.0 with complete SPDX 2.3 SBOM.
- **Zero Telemetry**: No phone-home telemetry, no external network requests, 100% offline-first.
- **Self-Contained Wheels**: Pre-compiled binary wheels available for macOS (ARM64/x86_64) and Linux (x86_64/aarch64) with automatic fallback to optimized CPU SIMD kernels.

Try it out, star the repository on GitHub, and let us know what you build!

#DataEngineering #Python #DataScience #OpenSource #MachineLearning #GPUComputing #Arrow #DuckDB #Polars #Pandas
