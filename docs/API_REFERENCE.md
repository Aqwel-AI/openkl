# OpenKL Complete Python API Reference

Welcome to the **OpenKL API Reference Guide**. This document details the top-level functions, methods, parameters, and executable examples across OpenKL, fulfilling **Phase 77**.

---

## 1. Top-Level File I/O & Scans

### `openkl.read_csv(filepath, delimiter=',', has_header=True, columns=None, usecols=None, device='auto') -> openkl.DataFrame`
Reads a delimited CSV file directly into contiguous SIMD/Metal columnar buffers via memory-mapping (`mmap`).

* **Parameters**:
  * `filepath` (*str*): Path to the CSV file.
  * `delimiter` (*str*, default `','`): Single-character delimiter.
  * `has_header` (*bool*, default `True`): Whether the first row represents column names.
  * `columns` (*sequence of str*, optional): List of columns to project and read.
  * `device` (*str*, default `'auto'`): Hardware compute backend (`'auto'`, `'metal'`, `'cuda'`, `'cpu'`).
* **Returns**: `openkl.DataFrame`

```python
import openkl as okl

df = okl.read_csv("data.csv", delimiter=",", columns=["id", "price"])
print(df.shape)
```

---

### `openkl.to_csv(df, filepath, delimiter=',') -> None`
Exports an OpenKL DataFrame to a delimited CSV text file with guaranteed floating-point precision round-trips (`std::numeric_limits<T>::max_digits10`).

* **Parameters**:
  * `df` (*openkl.DataFrame*): The DataFrame to serialize.
  * `filepath` (*str*): Target output file destination.
  * `delimiter` (*str*, default `','`): Field delimiter.

```python
okl.to_csv(df, "output.csv")
```

---

### `openkl.read_parquet(filepath, columns=None, device='auto') -> openkl.DataFrame`
Reads Apache Parquet files directly with column projection pushdown into 64-byte aligned OpenKL buffers.

* **Parameters**:
  * `filepath` (*str*): Filepath or URL.
  * `columns` (*sequence of str*, optional): Projected subset of columns.
  * `device` (*str*, default `'auto'`): Hardware target.

```python
df = okl.read_parquet("trips.parquet", columns=["vendor_id", "total_amount"])
```

---

### `openkl.scan_parquet(filepath) -> openkl.LazyFrame`
Lazily scans a Parquet file or multi-file glob pattern with predicate and projection pushdown.

```python
lazy_df = okl.scan_parquet("data/*.parquet").filter(okl.col("amount") > 100).select("id", "amount")
df = lazy_df.collect()
```

---

## 2. Embedded SQL & Query Execution

### `openkl.sql(query, caller_scope=None) -> openkl.DataFrame`
Executes ANSI SQL directly against in-memory OpenKL DataFrames present in the local caller scope.

* **Parameters**:
  * `query` (*str*): The SQL query string.
  * `caller_scope` (*dict*, optional): Explicit dictionary of tables to resolve (defaults to caller's `locals()` and `globals()`).
* **Returns**: `openkl.DataFrame`

```python
import openkl as okl

sales = okl.DataFrame({"region": ["East", "West"], "revenue": [1200.0, 3400.0]})
res = okl.sql("SELECT region, SUM(revenue) as total FROM sales GROUP BY region")
print(res)
```

---

## 3. Symbolic Expression DSL

### `openkl.col(name) -> openkl.Expr`
Creates a symbolic column reference expression for Polars-style DataFrame transformations.

```python
import openkl as okl

expr = (okl.col("price") * (1.0 - okl.col("discount"))).alias("net_price")
df = df.with_columns(expr)
```

---

## 4. Hardware Inspection & Telemetry

### `openkl.backend_info() -> dict`
Inspects active execution engines and available hardware accelerators.

* **Returns**: `dict` containing:
  * `active_backend`: `'Metal'`, `'CUDA'`, or `'CPU'`.
  * `metal_available`: `bool`.
  * `cuda_available`: `bool`.
  * `cpu_simd`: `bool` (64-byte aligned SIMD status).
  * `device_info`: Hardware string identifier.
  * `zero_copy_support`: `bool`.

```python
import openkl as okl

info = okl.backend_info()
print(f"Running on {info['active_backend']}: {info['device_info']}")
```

---

### `openkl.set_log_level(level) -> None`
Sets OpenKL internal execution logging and query planner verbosity.

* **Parameters**:
  * `level` (*str* or *int*): `'DEBUG'`, `'INFO'`, `'WARNING'`, or `'ERROR'`.

```python
import openkl as okl

okl.set_log_level("DEBUG")
```
