# OpenKL Public API Stability Policy & Governance Specification

This document defines the formal Public API contract, backward compatibility guarantees, and deprecation policy for OpenKL in compliance with **Phase 75**.

---

## 🏛️ Semantic Versioning (SemVer 2.0.0)

OpenKL adheres strictly to Semantic Versioning: `MAJOR.MINOR.PATCH`:

1. **PATCH (`x.y.Z`)**:
   - Backward-compatible bug fixes, performance optimizations, and documentation improvements.
   - Zero breaking changes to functions, class signatures, or returned types.
2. **MINOR (`x.Y.z`)**:
   - Backward-compatible new features, new vectorized kernels, and expanded dialect coverage.
   - Introduction of deprecation notices for methods scheduled for removal in the next major version.
3. **MAJOR (`X.y.z`)**:
   - Breaking changes to previously stable public interfaces.
   - Requires at least **one minor version cycle** of prior deprecation warnings.

---

## 🌐 Public vs. Private API Surface

### 1. Stable Public Surface (`openkl.*`)
All symbols explicitly enumerated in `openkl.__all__` are considered **Public and Stable**:
* **Core Types**: `openkl.DataFrame`, `openkl.Series`, `openkl.LazyFrame`, `openkl.Expr`.
* **I/O Functions**: `openkl.read_csv`, `openkl.to_csv`, `openkl.read_parquet`, `openkl.to_parquet`, `openkl.scan_csv`, `openkl.scan_parquet`.
* **Relational DSL**: `openkl.col`, `openkl.lit`, `openkl.when`, `openkl.sql`, `openkl.merge`, `openkl.join_asof`.
* **Hardware & Runtime Inspection**: `openkl.backend_info`, `openkl.is_metal_available`, `openkl.is_cuda_available`, `openkl.get_device_info`.
* **Compatibility Layer**: `openkl.enable_pandas_compat`, `openkl.disable_pandas_compat`, `openkl.is_pandas_compat_enabled`.

### 2. Internal / Private Surface
Any symbol prefixed with an underscore (e.g. `openkl._openkl`, `_tbl`, `_col`, `_private_data`) or modules not included in `__all__` are internal implementation details subject to change without notice.

---

## ⏳ Deprecation Policy

When an existing API method or argument is scheduled to be phased out:
1. It will raise a `FutureWarning` or `DeprecationWarning` detailing:
   - The reason for deprecation.
   - The recommended replacement API.
   - The targeted version where removal will take place.
2. The deprecated feature remains functional for a minimum of 2 minor releases before complete removal.
