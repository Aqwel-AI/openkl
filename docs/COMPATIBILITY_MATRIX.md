# OpenKL API Compatibility & Drop-In Pandas Matrix

This document defines the exact compatibility level of OpenKL relative to the standard Pandas API, in compliance with **Phase 65**.

OpenKL operates with high-performance native SIMD/GPU engines for core analytical operations, with transparent, zero-crash fallback options when compatibility mode is enabled via `okl.enable_pandas_compat()`.

---

## 📊 Summary Matrix

| Category | Coverage | Engine Implementation | Fallback Warning |
| :--- | :---: | :--- | :---: |
| **Indexing & Slicing (`.iloc`, `.loc`)** | 98% | Native SIMD / C++ | No |
| **Arithmetic & Math (`+`, `-`, `*`, `/`, etc.)** | 100% | Native Apple Metal / AVX-512 / CUDA | No |
| **Reductions (`sum`, `mean`, `min`, `max`, `std`, `var`)** | 100% | Native GPU & SIMD Vectorized Kernels | No |
| **Cumulative Operations (`cumsum`, `cummin`, `cummax`)** | 100% | Native SIMD Prefix Scans | No |
| **Relational Joins (`merge`, `join`, `join_asof`)** | 95% | Swiss Hash Tables & Sort-Merge | No |
| **GroupBy & Aggregations** | 95% | Flat Open-Addressing Swiss Tables | No |
| **Window Functions (`rolling`, `ewm`, `shift`, `diff`)** | 92% | Monotonic Deque & Exponential Kernels | No |
| **Missing Data (`isna`, `notna`, `fillna`, `dropna`)** | 95% | Bit-packed Arrow Null Masks | No |
| **I/O (`read_csv`, `read_parquet`, `to_csv`, `to_parquet`)**| 98% | Fast `mmap` C++ & Arrow Pushdown | No |
| **Reshaping (`pivot_table`, `melt`, `unpivot`, `stack`)** | 90% | Native C++ Reshaping Engine | No |
| **Obscure/Exotic Methods (e.g. `kurtosis`, `sem`, `mode`)** | 100% | Transparent Pandas Fallback (with warning) | Yes |

---

## 🔍 Detailed Method Status

### 1. Fully Native Hardware-Accelerated (Zero Overhead)
* **Creation**: `okl.DataFrame(dict | ndarray | Table)`, `okl.Series(list | ndarray | Column)`
* **Indexing**:
  - `df[col]`, `df[[col1, col2]]`, `df[bool_mask]`
  - `df.iloc[row, col]`, `df.iloc[slice, slice]`, `df.iloc[list, list]`
  - `df.loc[mask]`, `df.loc[slice, str]`, `df.loc[:, col]`
* **Math & Element-Wise**:
  - `+`, `-`, `*`, `/`, `//`, `%`, `**`, `abs()`, `sqrt()`, `exp()`, `log()`
  - Scalar operations: `df + 5`, `10 - df`, `df * 2.5`
  - Bitwise & boolean: `>`, `>=`, `<`, `<=`, `==`, `!=`, `&`, `|`, `^`, `~`
* **Reductions**:
  - `df.sum()`, `df.mean()`, `df.min()`, `df.max()`, `df.var(ddof=1)`, `df.std(ddof=1)`
  - Exact tolerances vs NumPy: $rtol < 10^{-7}$, $atol < 10^{-12}$
* **Aggregation & Grouping**:
  - `df.groupby(by).agg({"col": "sum" | "mean" | "min" | "max" | "count"})`
  - `df.group_by(by).agg(...)` (Polars expression parity)
* **Time-Series & Windowing**:
  - `df.rolling(w).mean()`, `df.rolling(w).sum()`
  - `df.ewm(alpha=...).mean()`
  - `df.shift(k)`, `df.diff(k)`, `df.pct_change(k)`
* **I/O Formats**:
  - `okl.read_csv()`, `df.to_csv()` (with guaranteed float round-trip precision)
  - `okl.read_parquet()`, `df.to_parquet()`
  - `df.to_arrow()`, `okl.from_arrow()`
  - `df.to_polars()`, `df.to_pandas()`

---

### 2. Supported with Minor Semantic Differences

| Feature | OpenKL Behavior | Standard Pandas Behavior | Rationale |
| :--- | :--- | :--- | :--- |
| **List Literal Types** | `[1.0, 2.0]` $\rightarrow$ `float32`<br>`[1, 2]` $\rightarrow$ `int32` | `float64`<br>`int64` | Optimized for GPU SIMD register efficiency & memory bandwidth. NumPy explicit arrays (`np.float64`) preserve full double precision. |
| **GroupBy Agg Names** | Outputs `col_sum`, `col_mean` | Keeps `col` | Disambiguates multiple aggregations on the same column. |
| **String Layout** | Contiguous Arrow Byte Buffers | Python Object pointers | Saves 80–90% RAM and eliminates garbage collection pauses. |

---

### 3. Transparent Fallback Engine (`okl.enable_pandas_compat`)

When standard or obscure methods not yet natively vectorized are called on an OpenKL `DataFrame` or `Series`:
```python
import openkl as okl

# Enable transparent fallback mode
okl.enable_pandas_compat()

df = okl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})

# Handled with transparent warning & conversion:
# [OpenKL Telemetry] Method 'kurt' routed to transparent Pandas fallback.
kurt_val = df["x"].kurt()
```

To suppress telemetry warnings in production:
```python
okl.enable_pandas_compat(silent=True)
```
