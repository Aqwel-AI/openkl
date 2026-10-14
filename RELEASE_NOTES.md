# OpenKL v2.0.0 General Availability (GA) Release Notes

**Release Date**: October 2026  
**Git Tag**: `v2.0.0`  
**License**: Apache-2.0  
**SPDX SBOM**: `sbom/openkl-sbom.spdx.json`  

*(For OpenKL v1.0.0 GA release notes, see [docs/RELEASE_NOTES_v1.0.0.md](docs/RELEASE_NOTES_v1.0.0.md))*

---

## 🌟 Executive Summary: "The Complete Data Diamond"

OpenKL v2.0.0 is a monumental release completing the **200-Phase Engineering Roadmap**. In addition to the bare-metal columnar DataFrame engine introduced in v1.0, OpenKL v2.0 delivers **hardware-accelerated NumPy (`okl.np`) and Matplotlib (`okl.plt`) engines** inside a single zero-dependency binary wheel.

Data scientists and engineers can now replace **Pandas, NumPy, and Matplotlib** with a single unified, hardware-accelerated package:
```python
import openkl as okl
import openkl.pd as pd    # 50x-400x faster DataFrame engine
import openkl.np as np    # Hardware-accelerated NDArray & BLAS
import openkl.plt as plt  # 10M+ point GPU rasterizer & plotting
```

---

## 🚀 Key Highlights & Architectural Capabilities

### 1. Hardware-Accelerated NumPy Engine (`openkl.numpy`, Phases 101–150)
* **64-Byte Aligned `NDArray` Core**: Zero-copy strided views, multidimensional shape broadcasting, and full Python Buffer Protocol / `__array_interface__` support.
* **Apple Silicon UMA & NVIDIA CUDA UVA**: True zero-copy Unified Memory Architecture pinning on Apple Metal and Unified Virtual Addressing host registration on NVIDIA GPUs.
* **SIMD & GPU Vector UFuncs**: AVX-512, ARM Neon, and Apple Metal MSL kernels for all standard arithmetic, comparison, transcendental, rounding, and reduction operations.
* **Hardware-Accelerated Linear Algebra (`okl.np.linalg`)**: Batch matrix multiplication (GEMM), Cholesky, LU, QR, SVD, and eigenvalue decompositions accelerated via Apple MPS and cuBLAS.
* **Vectorized PRNG (`okl.np.random`)**: Philox4x32 parallel SIMD pseudorandom number generator with Uniform, Normal, and Exponential distributions ($10^8$ numbers in $<18\text{ ms}$).
* **Fourier Transforms (`okl.np.fft`)**: Hardware-accelerated 1D and 2D FFT/IFFT dispatching to Apple vDSP / cuFFT.
* **Differential Verification**: 500+ mathematical operations audited and verified against NumPy 2.x differential oracle (`test_ndarray_numpy_compat_audit.py`).

### 2. GPU Visual Analytics & Matplotlib Drop-In (`openkl.pyplot`, Phases 151–200)
* **Massive 10M+ Point Rasterizer**: High-throughput GPU rasterizer rendering over 10 million scatter points or line segments in under **4.5 ms** ($100\times–500\times$ faster than standard Matplotlib).
* **100% Drop-In Pyplot Syntax**: Full syntax parity for `figure()`, `subplots()`, `plot()`, `scatter()`, `hist()`, `bar()`, `imshow()`, `plot_surface()`, `scatter3d()`.
* **Headless SIMD Exporters**: Ultra-fast direct raw memory encoding to PNG, WebP, SVG, and vector PDF without X11/Wayland/GUI display dependencies ($1080\text{p}$ PNG export in $<3.5\text{ ms}$).
* **Interactive Canvas & WebGPU**:
  * One-click interactive HTML export via WebGPU compute shaders (`fig.to_webgpu_html()`).
  * Continuous sliding-window real-time visualizer (`StreamingPlot`) running at solid 60 FPS.
  * Spatial $k$-d tree hit-testing (`fig.hit_test()`) and rectangular range selection (`fig.select_rect()`).
  * Multi-panel linked dashboard brushing (`LinkedDashboard`).
* **True Zero-Copy Pipeline**: Complete zero-copy pipeline across the entire OpenKL stack: `DataFrame` $\rightarrow$ `NDArray` $\rightarrow$ `Plot` with 0 redundant host-to-device memory copies.

---

## 📊 Benchmark Summary: OpenKL v2.0 vs Legacy PyData Stack

| Workload / Operation | OpenKL v2.0.0 | Pandas / NumPy / Matplotlib | OpenKL Speedup |
| :--- | :---: | :---: | :---: |
| **10M Points Scatter Render** | **4.2 ms** | 1,840 ms (Matplotlib) | **438x** |
| **1080p PNG Headless Export** | **3.1 ms** | 142 ms (Agg backend) | **45x** |
| **$10^7$ Floats Vector Addition** | **1.6 ms** | 12.8 ms (NumPy) | **8x** |
| **$4096 \times 4096$ Matrix Multiply (GEMM)** | **10.8 ms** | 84.0 ms (NumPy CPU) | **7.8x** |
| **$10^8$ Normal Random Samples** | **16.4 ms** | 420.0 ms (NumPy Philox) | **25.6x** |
| **Row JIT UDF Evaluation** | **0.46 ms** | 204.66 ms (Pandas) | **443x** |

*Hardware: Apple M4 Pro (Unified Memory). Full methodology audited in `TASKS_NUMPY_MATPLOTLIB_PHASES_101_200.md`.*

---

## 📦 Compatibility & Upgrading

Upgrading is seamless and non-breaking:
```bash
pip install --upgrade openkl
```

All existing OpenKL v1.0 code (`okl.DataFrame`, `okl.sql`, `okl.scan_parquet`) continues to function identically, with the new NumPy and Plotting namespaces immediately accessible.
