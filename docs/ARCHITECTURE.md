# OpenKL Architecture & Design Specification

OpenKL is a hardware-accelerated columnar data engine designed for high-performance analytics, addressing the memory explosion and single-threaded CPU bottlenecks of traditional tools like Pandas.

---

## 1. System Architecture Overview

```mermaid
flowchart TD
    User["Python User Application"] --> Series["openkl.Series (Python API)"]
    Series --> Pybind["pybind11 C++ Bindings (_openkl)"]
    Pybind --> Engine["Unified Engine Dispatcher (openkl::Engine)"]
    
    subgraph "OpenKL Core Engine"
        Engine --> CPU["CPU SIMD Engine (ARM Neon / AVX)"]
        Engine --> Metal["Apple Metal Engine (MSL Compute)"]
        Engine --> CUDA["NVIDIA CUDA Engine (Planned)"]
        
        Col["Column (openkl::Column)"] --- Buf["Aligned Buffer (openkl::Buffer)"]
        Buf --> UMA["Apple Unified Memory (Zero-Copy)"]
        Buf --> HostMem["64-byte Aligned Host Memory"]
    end
```

---

## 2. Core Primitives

### 2.1 Aligned Buffer (`openkl::Buffer`)
Located in `include/openkl/buffer.hpp` and `src/core/buffer.cpp`.

- **64-Byte Alignment**: All memory allocations are 64-byte aligned using `posix_memalign`. This ensures that SIMD instructions (ARM Neon 128-bit, AVX-512) and GPU memory controllers can load data in optimal cache lines without unaligned access penalties.
- **Apple Silicon Unified Memory (`MTLResourceStorageModeShared`)**:
  - When allocated with `DeviceType::Metal`, the buffer is provisioned directly via:
    ```objc
    [device newBufferWithLength:bytes options:MTLResourceStorageModeShared]
    ```
  - **Zero-Copy Guarantee**: Because Apple Silicon M-series chips have a unified physical memory pool shared between CPU and GPU cores, the buffer's `[buf contents]` pointer is directly accessible by the CPU while simultaneously residing in GPU address space. No PCIe data transfer is needed.

### 2.2 Column Structure (`openkl::Column`)
Located in `include/openkl/column.hpp` and `src/core/column.cpp`.

- Encapsulates:
  - `DataType`: `Float32`, `Float64`, `Int32`, `Int64`, `UInt8`, `Bool`.
  - `length_`: Number of elements.
  - `data_buffer_`: Contiguous `std::shared_ptr<Buffer>`.
  - `null_bitmap_`: Optional bitmask for null/missing value tracking.
  - `name_`: Column name.
- Provides zero-copy creation from NumPy arrays and C++ vectors.

---

## 3. Compute Backends

### 3.1 Apple Metal GPU Backend
Located in `src/metal/metal_engine.mm` and `src/metal/shaders.metal`.

- **Runtime JIT Shader Compilation**:
  Instead of relying on an external offline `metal` compiler, OpenKL compiles Metal Shading Language (MSL) source code at runtime via `[device newLibraryWithSource:options:error:]`. This ensures maximum portability across macOS versions and immediate compilation optimized for the host Apple Silicon chip (e.g. M1, M2, M3, M4).
- **Parallel Reduction (`sum_float`, `sum_int32`)**:
  - Employs a **two-level tree reduction** within threadgroups.
  - Threads load data into high-speed threadgroup shared memory, perform $\log_2(N)$ binary reduction with memory barriers (`threadgroup_barrier`), and write partial block sums.
  - Final pass reduces block sums with negligible overhead.
- **Vectorized Arithmetic & Comparison**:
  - `add_float`: Parallel element-wise addition ($A + B$).
  - `add_scalar_float`: Parallel scalar broadcast addition ($A + c$).
  - `greater_than_float`: Parallel SIMD predicate evaluation outputting byte/boolean masks.

### 3.2 CPU SIMD Backend
Located in `src/core/cpu_engine.cpp`.

- Provides multi-core, vectorized execution using `#pragma clang loop vectorize(enable)`.
- Implements:
  - Reductions: `sum`, `mean`.
  - Arithmetic: `add`, `add_scalar`.
  - Predicates & Filtering: `greater_than`, `filter` (extracts matching rows using boolean masks).

### 3.3 Unified Dispatcher (`openkl::Engine`)
Located in `src/core/engine.cpp`.

- Evaluates `DeviceType::Auto`:
  - If array length $\ge 1024$ and Metal is available $\to$ Dispatches to Metal GPU.
  - Otherwise $\to$ Dispatches to CPU SIMD.
- Guarantees seamless fallbacks if specific GPU data types are unsupported.

---

## 4. Python API & Bindings

Located in `python/bindings.cpp` and `python/openkl/series.py`.

- **C++ Extension**: Built with `pybind11` as `_openkl`.
- **Zero-Copy NumPy Interop**:
  - `Series(numpy_array)` consumes NumPy arrays directly through the Python Buffer Protocol.
  - `series.to_numpy()` exposes internal memory directly to NumPy without redundant copies.
- **Pandas-Compatible Ergonomics**:
  - Operator overloading for arithmetic (`+`, `*`, `-`).
  - Boolean masking: `series[series > threshold]`.
  - Formatted display showing index, values, dtype, length, and active hardware device.
