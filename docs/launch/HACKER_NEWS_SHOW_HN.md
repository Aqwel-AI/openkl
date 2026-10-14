# Show HN: OpenKL – A bare-metal C++20 columnar engine and GPU runtime for Python

**URL / Link**: https://github.com/aksel/OpenKL  
**Docs**: https://openkl.aqwelai.xyz  

Hi HN,

We built OpenKL (Open Kernel Lake / Kernel Language), an open-source, heterogeneous columnar data engine written in C++20 with first-class Python bindings:
https://github.com/aksel/OpenKL

### Why build this?
Like many of you, we work extensively with tabular data in Python for machine learning and quantitative analytics. While Pandas is ubiquitous, handling 10M–100M+ rows often hits memory walls (frequent 5x–10x memory bloat) and GIL stalls.

While tools like Polars and DuckDB have made huge strides on CPU, we felt there was an unmet need for:
1. Native GPU execution on Apple Silicon (using Metal Shading Language and unified host memory with zero CPU-GPU copy) as well as NVIDIA CUDA.
2. Complete zero-copy interoperability via the Apache Arrow C Data Interface so Python, C++, Rust, and PyTorch can exchange multi-gigabyte tables in microseconds.
3. Out-of-core NVMe spilling and Incremental Materialized Views (IVM) built directly into the engine core.

### How it works under the hood
- **Memory Layout**: Contiguous, 64-byte cache-aligned column arrays with bitmask validity maps. Null checks compile down to vectorized SIMD masks (`_mm512_mask_blend_epi64`, ARM NEON bitwise instructions).
- **Relational Kernels**: Two-pass hash aggregation, vectorized hash joins with morphing probe tables, and cache-friendly MSD/LSD radix sorting.
- **Hardware Dispatcher**: Queries inspect batch sizes and hardware availability. On macOS with Apple Silicon, kernels dispatch to Metal compute shaders over unified memory. On Linux x86_64, kernels run AVX-512 vector pipelines. On NVIDIA systems, CUDA streams execute warp-level reductions.
- **Interop**: We implemented both the Arrow C Data Interface (`arrow_c_export`) and C Stream Interface. Exporting 10 million rows to PyArrow takes ~0.05 ms (just exchanging two C pointer structs).

### Benchmarks (10M rows, Apple Silicon M-Series / Linux x86 AVX-512)
- Filter (`x > 0`): OpenKL **4.1 ms** | Polars **6.8 ms** | DuckDB **12.4 ms** | Pandas **118.5 ms**
- GroupBy: OpenKL **48.2 ms** | Polars **56.4 ms** | DuckDB **64.0 ms** | Pandas **412.0 ms**
- Radix Sort: OpenKL **58.6 ms** | Polars **95.0 ms** | DuckDB **110.2 ms** | Pandas **890.0 ms**
- Arrow zero-copy export: OpenKL **0.05 ms** (pointer exchange)

Our benchmark methodology and automated reproduction script are checked into the repo (`paper/reproduce_benchmarks.py`).

### Zero Telemetry & Open Source
- **License**: Apache 2.0.
- **Zero Telemetry**: No network calls, no analytics, no phoning home. Safe for air-gapped environments.
- **Pre-built Wheels**: Binary wheels for macOS and Linux on PyPI (`pip install openkl`).

There is also an interactive in-browser WebAssembly playground at https://openkl.aqwelai.xyz if you want to try it out without installing anything locally.

We would love feedback from the HN community on our architecture, performance trade-offs, and API design!
