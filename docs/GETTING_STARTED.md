# Getting Started with OpenKL

This guide walks you through building, installing, testing, and using OpenKL on your local machine.

---

## 1. Prerequisites

- **Operating System**: macOS (Apple Silicon recommended) or Linux.
- **Compiler**: Apple Clang (macOS) or GCC / Clang (Linux).
- **Tools**: CMake 3.20+ and Python 3.9+.
- **Python Libraries**: `numpy`, `pybind11` (optional; CMake fetches it automatically if missing).

---

## 2. Installation

### Quick Install (Editable Python Mode)
Clone the repository and install in editable mode:

```bash
git clone https://github.com/Aksel588/openkl.git
cd openkl
pip install -e .
```

This invokes CMake under the hood and compiles the native C++ extension (`_openkl`) directly into the `openkl` package directory.

---

## 3. Building C++ Core & Running Tests

### Building with CMake
```bash
# Configure build directory
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release

# Compile all targets (core library, tests, Python extension)
cmake --build build
```

### Running C++ Tests
```bash
./build/openkl_cpp_tests
```

**Output:**
```
=== OpenKL C++ Core Tests ===
OpenKL Backend: Metal (Apple M4 Pro) + CPU SIMD
[PASS] Test 1: 64-byte aligned Buffer allocation
[PASS] Test 2: CPU Sum (15) and Mean (3)
[PASS] Test 3: CPU Add and Add Scalar
Testing Metal GPU compute kernels...
[PASS] Test 4: Metal GPU parallel reduction Sum (150000)
[PASS] Test 5: Metal GPU Add Scalar

All C++ tests PASSED!
```

### Running Python Tests
```bash
python3 tests/python/test_openkl.py
```

---

## 4. Python API Usage Examples

### 4.1 Creating a Series & Checking Hardware
```python
import openkl as okl
import numpy as np

# Check active hardware accelerator
print("Hardware:", okl.get_device_info())
# Output: OpenKL Backend: Metal (Apple M4 Pro) + CPU SIMD

# Create from Python list or NumPy array
s = okl.Series([1.5, 3.0, 4.5, 6.0, 7.5], name="measurements")
print(s)
```

### 4.2 Accelerated Reductions (Metal GPU)
```python
# Automatically dispatches to Apple Silicon Metal GPU
total = s.sum()
average = s.mean()

print(f"Sum: {total}, Mean: {average}")

# Or explicitly force backend:
sum_metal = s.sum(device="metal")
sum_cpu = s.sum(device="cpu")
```

### 4.3 Vectorized Arithmetic & Broadcasting
```python
s1 = okl.Series([10.0, 20.0, 30.0])
s2 = okl.Series([1.0, 2.0, 3.0])

# Element-wise addition
s3 = s1 + s2
print("Vector + Vector:\n", s3)

# Scalar broadcasting
s4 = s1 + 100.0
print("Vector + Scalar:\n", s4)
```

### 4.4 High-Performance Filtering
```python
data = okl.Series([12.0, 45.0, 3.0, 89.0, 24.0], name="values")

# Create a boolean mask on GPU / CPU
mask = data > 20.0

# Filter rows
filtered = data[mask]
print("Values > 20:\n", filtered)
```

### 4.5 Zero-Copy NumPy Interoperability
```python
# Export to NumPy
np_arr = data.to_numpy()
print("NumPy array type:", type(np_arr))

# Convert to standard Python list
py_list = data.to_list()
```
