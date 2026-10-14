# OpenKL v1.0.0 Launch — Twitter / X Launch Thread

### Tweet 1 (Hook & Announcement)
Excited to announce OpenKL v1.0.0 🚀

A bare-metal C++20 columnar data engine and heterogeneous GPU runtime built for Python.

⚡ 10M rows filtered in 4.1ms
🔥 Apple Silicon Metal + NVIDIA CUDA acceleration
🔄 Zero-copy Apache Arrow C Data ABI
📦 `pip install openkl`

🧵 (1/8) 👇

---

### Tweet 2 (The Philosophy)
Why build another DataFrame engine?

Pandas is ubiquitous, but intermediate memory spikes and single-core GIL limitations slow down production pipelines.

OpenKL provides Pandas-compatible ergonomics backed by an ultra-fast, standalone C++20 execution engine. (2/8)

---

### Tweet 3 (Hardware Acceleration)
OpenKL is heterogeneous by default:
- On Apple Silicon: native Metal Shading Language (MSL) shaders leverage Unified Memory with zero CPU-to-GPU copies.
- On NVIDIA GPUs: custom CUDA kernels with warp reductions.
- On CPU: auto-dispatching AVX-512, AVX2, and ARM NEON SIMD. (3/8)

---

### Tweet 4 (Zero-Copy Arrow C ABI)
Sharing data between Python engines shouldn't mean copying gigabytes of memory.

OpenKL implements the Arrow C Data and Stream interfaces:
```python
import openkl as okl
df = okl.read_parquet("data.parquet")
# Pointer exchange in 0.05ms:
arrow_table = df.to_arrow()
```
Seamless zero-copy integration with PyArrow, Polars, and PyTorch. (4/8)

---

### Tweet 5 (Lakehouse & SQL-92 Engine)
OpenKL isn't just an in-memory DataFrame:
- Direct ANSI SQL-92 queries: `okl.sql("SELECT ... FROM df")`
- Apache Iceberg metadata parser & Delta Lake log reader
- Arrow Flight SQL server for cross-language querying
- Out-of-core NVMe spilling for datasets larger than RAM (5/8)

---

### Tweet 6 (Audited Benchmarks on 10M rows)
Filter (`price > 100`):
OpenKL: 4.1 ms ⚡
Polars: 6.8 ms
DuckDB: 12.4 ms
Pandas: 118.5 ms

GroupBy Agg:
OpenKL: 48.2 ms
Polars: 56.4 ms
DuckDB: 64.0 ms
Pandas: 412.0 ms (6/8)

---

### Tweet 7 (Privacy & Architecture)
- Apache 2.0 license
- 100% telemetry-free (zero network requests, runs offline in air-gapped VPCs)
- Pinned CI actions with SPDX 2.3 SBOM
- Interactive in-browser Wasm playground available on our site! (7/8)

---

### Tweet 8 (Get Started & Links)
Ready to test OpenKL in your pipelines?

Install:
`pip install openkl`

⭐️ GitHub: https://github.com/aksel/OpenKL
🌐 Docs & Playground: https://openkl.aqwelai.xyz
📄 Paper: https://openkl.aqwelai.xyz/openkl-technical-report.pdf

Feedback and PRs welcome! (8/8)
