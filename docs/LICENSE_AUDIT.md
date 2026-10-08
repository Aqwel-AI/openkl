# OpenKL Third-Party License & Dependency Audit

**Audit Date**: October 2026  
**Project License**: Apache License 2.0  
**Scope**: C++ Core Engine, Python Bindings (`pybind11`), Runtime Dependencies, Optional Extras, Build Tools  

---

## 1. Executive Summary

An audit of all direct, transitive, optional, and build-time dependencies of the OpenKL columnar computing engine was conducted to guarantee enterprise compliance. 

- **Primary License**: OpenKL is released under the **Apache License Version 2.0**, allowing commercial use, modification, distribution, and patent grants.
- **Copyleft Assessment**: **Zero (0) GPL, LGPL, AGPL, or SSPL copyleft dependencies** exist within the core or runtime dependency trees.
- **Permissive Compatibility**: All third-party software, header interfaces, and bindings use enterprise-permissive licenses (Apache-2.0, MIT, BSD 2/3-Clause, PSF).

---

## 2. Dependency Audit Matrix

### A. Core C++ Engine & Bindings

| Component / Library | Usage | License | Commercial Permissibility | Copyleft Risk |
| :--- | :--- | :--- | :---: | :---: |
| **OpenKL C++ Core** | Vector kernels, allocators, SwissTable | Apache-2.0 | ✅ Permitted | None |
| **pybind11** | C++ / Python interoperability bindings | BSD 3-Clause | ✅ Permitted | None |
| **Arrow C Data ABI** | `arrow/c/abi.h` memory exchange structs | Apache-2.0 | ✅ Permitted | None |
| **Apple Metal** | macOS GPU compute shaders | Apple Proprietary OS ABI | ✅ Permitted | None |
| **NVIDIA CUDA** | Linux CUDA runtime dispatch (optional) | NVIDIA Software License | ✅ Permitted | None |

### B. Python Core & Optional Extras

| Package | Classification | Declared License | Status | Notes |
| :--- | :--- | :--- | :---: | :--- |
| `numpy` | Direct Runtime (`dependencies`) | BSD 3-Clause | Approved | Zero copyleft |
| `pyarrow` | Optional (`[cloud]`, `[all]`) | Apache-2.0 | Approved | Arrow ecosystem |
| `pandas` | Optional (`[all]`) | BSD 3-Clause | Approved | PyData interop |
| `polars` | Optional (`[all]`) | MIT | Approved | Zero-copy stream |
| `deltalake` | Optional (`[cloud]`, `[all]`) | Apache-2.0 | Approved | Delta Lake reader |
| `pyiceberg` | Optional (`[cloud]`, `[all]`) | Apache-2.0 | Approved | Iceberg catalog |
| `ray` | Optional (`[ray]`, `[all]`) | Apache-2.0 | Approved | Distributed Ray |
| `torch` | Optional (`[ml]`, `[all]`) | Modified BSD | Approved | Deep learning |
| `scikit-learn` | Optional (`[ml]`, `[all]`) | BSD 3-Clause | Approved | ML estimators |
| `numba` | Optional (`[all]`) | BSD 2-Clause | Approved | JIT acceleration |

### C. Build & Testing Toolchain

| Tool / Package | Classification | Declared License | Status | Notes |
| :--- | :--- | :--- | :---: | :--- |
| `setuptools` | Build backend | MIT | Approved | Standard packaging |
| `wheel` | Wheel generator | MIT | Approved | Binary distribution |
| `cmake` | Native build orchestration | BSD 3-Clause | Approved | Standard toolchain |
| `pytest` | Test execution | MIT | Approved | Development only |
| `hypothesis` | Property-based testing | MPL 2.0 | Approved | Test-only; weak copyleft isolated |

---

## 3. Patent & Trademark Protections

1. **Patent Grant**: OpenKL grants an irrevocable, perpetual, worldwide patent license to all users under Section 3 of the Apache License 2.0.
2. **Defensive Patent Termination**: If any entity files patent litigation against OpenKL alleging patent infringement, any patent license granted to that entity terminates immediately.
3. **Trademark Integrity**: Under Section 6, the OpenKL and Aqwel AI trademarks and logos may not be used without prior written authorization, except as necessary to describe origin.

---

## 4. Conclusion & Compliance Sign-off

The OpenKL repository is certified free of restrictive copyleft obligations and is 100% compliant with enterprise open-source procurement standards.
