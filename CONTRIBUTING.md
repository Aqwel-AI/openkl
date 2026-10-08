# Contributing to OpenKL

Thank you for your interest in contributing to **OpenKL**! We welcome contributions from data engineers, systems programmers, machine learning researchers, and scientific computing developers.

---

## Code of Conduct

All contributors and participants are expected to adhere to our [Code of Conduct](CODE_OF_CONDUCT.md). Please read it to ensure a welcoming and inclusive community.

---

## Repository Architecture

OpenKL is engineered as a hybrid high-performance columnar data engine:
- **C++20 Core (`src/`, `include/`)**: SIMD vectorized execution kernels, memory-mapped I/O, SwissTable aggregations, Arrow C Data bridge, GPU abstraction layer.
- **Python Bindings (`src/bindings/`)**: Low-overhead `pybind11` bridge exposing native C++ memory buffers directly to Python.
- **Python Package (`python/openkl/`)**: High-level DataFrame, Series, LazyFrame, SQL, ML, Graph, Geo, and Distributed APIs.
- **Test Suite (`tests/cpp/`, `tests/python/`)**: C++ GoogleTest unit tests and Python `pytest` / `hypothesis` differential property tests.

---

## Setting Up Your Development Environment

### Prerequisites
- **Compiler**: Clang 15+ (macOS/Linux), GCC 12+ (Linux), or MSVC 2022 (Windows) supporting C++20.
- **Build System**: CMake 3.20+ and Ninja (recommended).
- **Python**: Python 3.9 to 3.13 with `pip`, `wheel`, and `virtualenv` or `conda`.

### 1. Clone the Repository
```bash
git clone https://github.com/AkselAghajanyan/openkl.git
cd openkl
git submodule update --init --recursive
```

### 2. Set Up Python Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -r requirements-dev.txt || pip install pytest pytest-cov hypothesis numpy pandas pyarrow
```

### 3. Build C++ Engine & Python Bindings
```bash
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc 2>/dev/null || sysctl -n hw.ncpu)
cd ..

# Install in editable development mode
pip install -e . --no-build-isolation
```

---

## Running the Test Suites

### Native C++ Unit Tests (GoogleTest)
```bash
./build/openkl_cpp_tests
```
All C++ tests should pass with 100% success.

### Python Integration & Unit Tests (Pytest)
```bash
PYTHONPATH=python pytest tests/python/ -v
```

### Differential Property Tests (Hypothesis)
```bash
PYTHONPATH=python pytest tests/python/test_differential.py -v
```

### Parser Fuzzing & Memory Safety Tests
```bash
PYTHONPATH=python pytest tests/python/test_fuzzing.py tests/python/test_edge_cases.py -v
```

---

## Coding Standards

### C++ Guidelines
- Standard: **C++20**.
- Memory Management: Zero raw `new`/`delete`. Always use RAII, `std::unique_ptr`, `std::shared_ptr`, or custom slab allocators.
- SIMD: Use portable compiler intrinsics (`AVX2`, `AVX-512`, `ARM NEON`) guarded by runtime feature detection (`__builtin_cpu_supports` or CPUID).
- Formatting: Follow `clang-format` (Google style with 4-space indentation and 100-character line limit).

### Python Guidelines
- Compliance: **PEP 8**, **PEP 484** (complete type annotations), and **PEP 561** (`py.typed`).
- Public API: Every public method on `DataFrame`, `Series`, `LazyFrame` must have docstrings in NumPy format with copy-pasteable examples.
- Imports: Avoid heavy top-level imports (`torch`, `ray`, `deltalake`); use lazy-imports within functions or classes.

---

## Pull Request Guidelines

1. **Open an Issue First**: For non-trivial features or architectural shifts, please open an issue to discuss design.
2. **Feature Branch**: Create your branch from `main`: `git checkout -b feature/your-feature-name`.
3. **Write Tests**: Every new feature or bugfix must be accompanied by comprehensive tests in `tests/python/` and/or `tests/cpp/`.
4. **Performance Gate**: Ensure your changes do not regress benchmarks (`tests/python/test_perf_gate.py`).
5. **Clear Commit Messages**: Follow the Conventional Commits specification (e.g., `feat(core): ...`, `fix(sql): ...`, `perf(simd): ...`).
6. **Submit PR**: Complete the PR template checklist and request review from maintainers.

---

## Reporting Bugs & Requesting Features

- **Bug Reports**: Please include a minimal, reproducible example (MRE), hardware specs, and Python/OS version.
- **Feature Requests**: Describe the use case, why existing libraries (Pandas/Polars/DuckDB) fall short, and the proposed OpenKL API.
- **Security Vulnerabilities**: Do **NOT** file public issues for security vulnerabilities. See [SECURITY.md](SECURITY.md) for confidential disclosure instructions.
