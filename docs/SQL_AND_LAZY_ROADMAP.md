# OpenKL: SQL vs. Non-SQL Big Data Strategy & Architectural Roadmap

## 🎯 Executive Summary & Architectural Motivation

Big data practitioners typically divide into two distinct camps:
1. **SQL-Centric Users**: Data engineers, analysts, and database architects who write ANSI SQL queries (`SELECT`, `WHERE`, `GROUP BY`, `JOIN`, `HAVING`) and want direct query execution over in-memory columnar data without spinning up external servers.
2. **DataFrame / Code-Centric Users (Who do NOT want to use SQL)**: Python data scientists, ML engineers, and Pandas users who prefer fluent Python method chaining (`df.filter(...).groupby(...).agg(...)`), strongly typed expressions, IDE autocompletion, and zero context switching.

**OpenKL provides first-class support for both paradigms on top of the exact same zero-copy columnar foundation (Apple Metal UMA, NVIDIA CUDA Unified Memory, and 64-byte aligned CPU buffers).**

```mermaid
flowchart TD
    subgraph Core["OpenKL Zero-Copy Columnar Core"]
        Buf["64-Byte Aligned Buffers / Apple Metal UMA / NVIDIA CUDA Managed"]
        Arrow["Contiguous Apache Arrow UTF-8 Strings & Dict Encodings"]
    end

    subgraph DualInterfaces["Dual User-Facing Interfaces"]
        direction TB
        SQL["🏛️ SQL Paradigm (okl.sql)\n- ANSI SQL over in-memory DataFrames\n- Auto-scope table registration\n- SQLite & DBAPI read_sql() / to_sql()"]
        Code["⚡ DataFrame Paradigm (No SQL Needed)\n- Fluent method chaining\n- df.filter(), df.groupby(), df.merge()\n- Vectorized Series arithmetic & .str accessors"]
        Lazy["🧠 LazyFrame Optimizer (Polars/Spark Style)\n- Logical DAG planning\n- Predicate & projection pushdown\n- Apple Metal & CUDA GPU Kernel Fusion"]
    end

    subgraph Engines["Relational & Hardware Engines"]
        RelEngine["OpenKL Relational Engine (C++ / Metal / CUDA)"]
        SQLiteEngine["SQLite Zero-Copy Memory & Streaming Engine"]
    end

    SQL --> SQLiteEngine --> Core
    Code --> RelEngine --> Core
    Lazy --> RelEngine --> Core
```

---

## 📋 Comprehensive Phase Division

| Phase | Title | Primary Beneficiary | Description |
| :--- | :--- | :--- | :--- |
| **Phase 7** | **Embedded SQL Engine & SQLite Interop** | SQL Users & Database Pipelines | In-memory SQL execution (`okl.sql`) over DataFrames, auto-discovery of variables, and streaming `read_sql` / `to_sql`. |
| **Phase 8** | **Lazy Evaluation & GPU Kernel Fusion (`LazyFrame`)** | Non-SQL / Python Developers | DAG execution planner, automatic projection pushdown, predicate pushdown, and single-pass GPU kernel fusion. |
| **Phase 9** | **Window Functions & Analytical Rollups** | Both SQL and DataFrame Users | SQL `OVER (PARTITION BY ...)` and DataFrame `.rolling()`, `.shift()`, `.rank()`, `.pct_change()`. |
| **Phase 10**| **Out-of-Core Spill-to-Disk Processing** | Large-Scale Big Data (>RAM) | Streaming chunked execution and external merge sorting for datasets larger than system memory. |
| **Phase 11**| **Temporal Engine & Time-Series Analytics** | Quantitative & Financial Big Data | High-precision nanosecond timestamps, `.dt` accessors, `merge_asof` joins, and resampling. |

---

## 🏛️ Phase 7: Embedded SQL Engine & SQLite Interoperability (Active)

### Objectives
- **In-Memory SQL Querying (`okl.sql`)**:
  Execute standard SQL queries directly over `openkl.DataFrame` objects in Python:
  ```python
  import openkl as okl

  employees = okl.DataFrame({
      "name": ["Alice", "Bob", "Charlie", "David"],
      "dept": ["Eng", "Eng", "Sales", "Sales"],
      "salary": [120000.0, 140000.0, 90000.0, 95000.0]
  })

  # Direct SQL execution - auto-registers 'employees' from caller scope!
  top_earners = okl.sql("""
      SELECT dept, AVG(salary) AS avg_salary, COUNT(*) AS head_count
      FROM employees
      WHERE salary > 90000
      GROUP BY dept
      ORDER BY avg_salary DESC
  """)
  ```
- **Database Streaming I/O**:
  - `okl.read_sql(query, con)`: Stream SQL query results directly into an OpenKL DataFrame.
  - `df.to_sql(table_name, con)`: Fast batch insert of OpenKL columnar buffers into any SQL database.

---

## ⚡ Phase 8: Lazy Execution, Query Planner & GPU Kernel Fusion (`LazyFrame`)

### Objectives
- Designed specifically for developers who **do not want to write SQL** but want the speed optimizations of a relational database planner.
- Build an abstract syntax tree (AST) via `df.lazy()`:
  ```python
  plan = (
      df.lazy()
      .filter(okl.col("age") > 25)
      .select(["name", "salary", "department"])
      .groupby("department")
      .agg({"salary": "mean"})
  )
  result = plan.collect()  # Compiles and dispatches fused kernels to Metal/CUDA
  ```
- **Query Optimization Passes**:
  - **Projection Pushdown**: Loads only needed columns during file scanning.
  - **Predicate Pushdown**: Evaluates filters inside the CSV/Parquet reader before copying to RAM.
  - **GPU Kernel Fusion**: Combines chained mathematical expressions (e.g. `(a * 2.5) + (b / 10.0)`) into a **single GPU compute dispatch**, eliminating intermediate buffer allocations.

---

## 📊 Phase 9: Window Functions & Analytical Rollups (Completed ✅)

### Dual-Interface Architecture
OpenKL provides parity between ANSI SQL analytical queries and native Python DataFrame / Series method chaining:

1. **Native C++ Acceleration (`openkl::window`)**:
   - Discrete shifts & differences: `shift(col, periods, fill_value)`, `diff(col, periods)`, `pct_change(col, periods)`
   - Ranking strategies: `rank(col, method, ascending)` supporting `Average`, `Min`, `Max`, `Dense`, `First`
   - High-throughput sliding windows with monotonic deque: `rolling_sum`, `rolling_mean`, `rolling_min`, `rolling_max`, `rolling_std`, `rolling_var`
   - Cumulative aggregations: `cumsum`, `cumprod`, `cummin`, `cummax`
   - Partitioned GroupBy window operations: `GroupBy::shift`, `GroupBy::diff`, `GroupBy::pct_change`, `GroupBy::cumsum`, `GroupBy::rank`, `GroupBy::rolling_mean`, `GroupBy::rolling_sum`
2. **DataFrame & Series API**:
   - Vectorized `s.shift()`, `s.diff()`, `s.pct_change()`, `s.rank()`, `s.cumsum()`, `s.cumprod()`, `s.cummin()`, `s.cummax()`
   - Sliding window rolling objects: `s.rolling(window, min_periods).mean()`, `df.rolling(window).mean()`
   - Partitioned window operations: `df.groupby("dept")["salary"].rolling(2).mean()`, `df.groupby("dept")["salary"].shift(1)`
3. **ANSI SQL Engine (`okl.sql`)**:
   - `SELECT dept, salary, ROW_NUMBER() OVER (PARTITION BY dept ORDER BY salary), AVG(salary) OVER (PARTITION BY dept ORDER BY salary ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) FROM df`
4. **Lazy Evaluation (`openkl.LazyFrame` & `okl.col`)**:
   - Lazy symbolic AST expressions: `okl.col("salary").shift(1)`, `okl.col("salary").diff(1)`, `okl.col("salary").rolling_mean(2)`

---

## 💾 Phase 10: Out-of-Core Spill-to-Disk Processing (Completed ✅)

### Dual-Interface Architecture & Zero-Copy Spill
OpenKL delivers robust out-of-core processing capabilities designed to effortlessly analyze datasets that far exceed physical RAM (e.g., 100 GB on a 16 GB machine):

1. **High-Speed Binary Spill Serialization Format (`.okls`)**:
   - Magic identifier `OKLS` (0x4F4B4C53) with schema header encoding column names, `DataType` tags, and lengths.
   - Raw memory buffer dumps at NVMe sequential transfer speeds (3–7 GB/s), bypassing costly text/JSON parsing.
   - Preserves 64-byte alignment, UTF-8 Arrow string tables, and categorical dictionary encodings without compression overhead.
   - C++ API: `openkl::spill::write_table(path, table)` and `openkl::spill::read_table(path)`.
   - Python API: `df.to_spill(path)` and `okl.read_spill(path)`.

2. **External Merge Sort (`spill::external_sort`)**:
   - Out-of-core sorting with bounded memory footprint via configurable `max_chunk_rows`.
   - **Phase 1 (Run Generation)**: Slices input table into in-memory chunks of size `max_chunk_rows`, sorts each run using SIMD/parallel sorting, and spills them as `.okls` files to disk.
   - **Phase 2 (K-way Priority Queue Merge)**: Employs a $K$-way min-heap priority queue to stream and merge runs into a single sorted output `.okls` table.
   - Python API: `df.sort_values(by="col", ascending=True, max_chunk_size=100_000)`.

3. **Partitioned Grace Hash Join (`spill::external_merge`)**:
   - Disk-backed hash join partitioner for datasets exceeding physical memory.
   - Hashes left and right tables across $B$ disk partition buckets (`partition_0_left.okls`, `partition_0_right.okls`, ...).
   - In-memory equi-join executed bucket-by-bucket, vertically concatenating results into a consolidated output table.
   - Python API: `df1.merge(df2, on="key", how="inner", max_partitions=8)`.

4. **Chunked Streaming Pipelines**:
   - `df.iter_batches(batch_size=N)`: Generator yielding chunked `openkl.DataFrame` batches for low-memory iterating.
   - `okl.iter_csv_batches(path, batch_size=N)`: Zero-copy Arrow streaming CSV chunks.
   - `okl.iter_parquet_batches(path, batch_size=N)`: Low-footprint Parquet chunk streaming.
   - `okl.concat([df1, df2, ...])` / `openkl::Table::concat`: Multi-table vertical concatenation for consolidating streaming batches.

---

## ⏱️ Phase 11: Temporal Engine & Time-Series Analytics (`merge_asof`, `.dt` Accessors, Resampling)

### Objectives
Big data in quantitative finance, telecom, IoT, and system monitoring is fundamentally time-series data. Pandas suffers from massive CPU overhead and memory inflation when working with timestamps. Phase 11 brings native, nanosecond-precision temporal analytics into OpenKL:

1. **Native Temporal Column Layout (`Timestamp[ns]` & `Duration[ns]`)**:
   - Physical representation as contiguous 64-bit signed integers (`int64_t`) representing nanoseconds since UNIX epoch (1970-01-01 00:00:00 UTC).
   - Zero pointer indirection, 64-byte aligned, direct GPU and SIMD math compatibility.
   - Seamless bidirectional conversion with ISO-8601 strings, UNIX epoch, Python `datetime.datetime`, and NumPy `datetime64[ns]`.

2. **Vectorized `.dt` Accessors (`s.dt`)**:
   - `s.dt.year`, `s.dt.month`, `s.dt.day`, `s.dt.hour`, `s.dt.minute`, `s.dt.second`, `s.dt.microsecond`, `s.dt.nanosecond`.
   - `s.dt.dayofweek`, `s.dt.dayofyear`, `s.dt.quarter`, `s.dt.is_leap_year`.
   - Date truncation: `s.dt.floor("1h")`, `s.dt.ceil("1D")`, `s.dt.round("15m")`.

3. **High-Performance `merge_asof` Joins (`openkl::temporal::merge_asof`, `df.merge_asof`, `okl.merge_asof`)**:
   - Relational alignment of asynchronous time series (e.g. aligning market orders to irregular market quote updates).
   - Directions: `backward` (previous or exact timestamp), `forward` (next or exact timestamp), and `nearest`.
   - Group-partitioned as-of joins (`by="symbol"`).
   - Tolerance bounds (`tolerance=1_000_000_000` for 1 second max match difference).

4. **Time-Series Resampling & Temporal Rolling**:
   - Resampling down-sampling / up-sampling: `df.resample("1s").mean()`, `df.resample("1h").sum()`, `df.resample("1D").agg(...)`.
   - Time-duration sliding windows: `df.rolling("30s").mean()`.


