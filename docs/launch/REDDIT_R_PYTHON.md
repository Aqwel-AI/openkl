# [r/Python] We built OpenKL – a C++20 columnar data engine with Apple Metal & CUDA GPU acceleration

**Title**: OpenKL: A bare-metal C++20 columnar engine for Python with Apple Metal & CUDA acceleration (v1.0.0 released)

Hey r/Python!

Over the past year, we've been working on **OpenKL**, an open-source columnar analytics engine designed to bring bare-metal performance and GPU acceleration to Python workflows without sacrificing ergonomics.

GitHub: https://github.com/aksel/OpenKL  
Docs: https://openkl.aqwelai.xyz  
PyPI: `pip install openkl`

### Why OpenKL?
Most Python data scientists love the Pandas API, but scaling it past a few million rows quickly runs into memory ballooning and single-threaded bottlenecks. While Polars and DuckDB are fantastic on multi-core CPUs, we wanted an engine that:
1. **Accelerates natively on Apple Silicon GPUs (Metal)** using Unified Memory with zero CPU-to-GPU data copy.
2. **Accelerates natively on NVIDIA GPUs (CUDA)** without needing separate libraries.
3. **Supports zero-copy Apache Arrow C Data Interface**, allowing nanosecond data exchange between OpenKL, PyArrow, Polars, and PyTorch.
4. **Has a drop-in Pandas alias** (`import openkl.pandas as pd`) so existing scripts run with minimal changes.

### Quick Example:
```python
import openkl as okl

# Reads columnar Parquet directly into cache-aligned memory
df = okl.read_parquet("large_dataset.parquet")

# Filter and GroupBy auto-dispatched to GPU / SIMD
summary = (
    df[df["amount"] > 100.0]
    .groupby("category")
    .agg({"amount": "sum", "quantity": "mean"})
)

print(summary.head())
```

Or Pandas migration:
```python
import openkl.pandas as pd

df = pd.read_csv("data.csv")
res = df[df["score"] > 80].sort_values("timestamp")
```

### Benchmarks (10M rows):
- **Filter**: OpenKL 4.1 ms vs Pandas 118.5 ms (28x faster)
- **GroupBy**: OpenKL 48.2 ms vs Pandas 412.0 ms (8.5x faster)
- **Radix Sort**: OpenKL 58.6 ms vs Pandas 890.0 ms (15x faster)
- **Arrow export**: 0.05 ms (direct pointer handoff)

### Details:
- 100% Apache-2.0 open-source
- Pre-compiled binary wheels for macOS (ARM/Intel) and Linux (x86_64/ARM64)
- Zero external C++ system dependencies to install (`pip install openkl` works out-of-the-box)
- Completely telemetry-free

Check out the repo, run the benchmarks yourself, and let us know your thoughts!
