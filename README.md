# OpenKL

OpenKL is a hardware-accelerated columnar data engine designed for high-performance data processing and analytics across heterogeneous compute backends, including Apple Silicon (Metal), NVIDIA GPUs (CUDA), and multi-core CPUs.

## Architecture

- **`include/openkl/`**: Core C++ header definitions (`Buffer`, `Column`, `DataType`, `Engine`).
- **`src/core/`**: 64-byte aligned memory allocation, column abstractions, CPU SIMD vectorization, and unified dispatch.
- **`src/metal/`**: Apple Metal backend leveraging Apple Silicon Unified Memory Architecture (UMA) for zero-copy GPU compute and parallel reductions.
- **`src/cuda/`**: Architecture ready for NVIDIA CUDA acceleration kernels.
- **`python/openkl/`**: High-level Python columnar API (`Series`) with seamless NumPy interoperability and pybind11 C++ bindings.

## Quickstart (Python)

```bash
# Build & install in editable mode
pip install -e .
```

```python
import openkl as okl
import numpy as np

# Create a hardware-accelerated Series
s = okl.Series([10.0, 20.0, 30.0, 40.0], name="values")
print(s)

# Accelerated reduction (automatically dispatches to Metal on Apple Silicon)
print("Sum:", s.sum())
print("Mean:", s.mean())

# Vectorized arithmetic & scalar operations
s2 = s + 5.0
print("Vector + scalar:\n", s2)

# Filtering with boolean masks
mask = s > 25.0
filtered = s.filter(mask)
print("Filtered:\n", filtered)
```

## Building C++ Core & Tests

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build

# Run C++ Unit Tests
./build/openkl_cpp_tests

# Run Python Tests
python3 tests/python/test_openkl.py
```
