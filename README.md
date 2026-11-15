<p align="center">
  <img src="assets/openkl-banner.png" alt="OpenKL: heterogeneous GPU and columnar engine for Python" width="100%">
</p>

<h1 align="center">OpenKL</h1>

<p align="center">
  <strong>One dataframe and SQL API across the CPU and Apple, NVIDIA and AMD GPUs.</strong>
</p>

<p align="center">
  <a href="https://github.com/Aksel588/openkl/actions/workflows/ci.yml"><img src="https://github.com/Aksel588/openkl/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/openkl/"><img src="https://img.shields.io/pypi/v/openkl" alt="PyPI"></a>
  <a href="docs/installation.rst"><img src="https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue" alt="Python 3.10 to 3.13"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/status-alpha-orange" alt="Status: alpha">
</p>

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#performance">Performance</a> ·
  <a href="#devices">Devices</a> ·
  <a href="#terminal-workspace">Terminal</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="#contributing">Contributing</a>
</p>

---

OpenKL is a columnar analytics library for Python with a C++17 core. It provides arrays, DataFrames, SQL, thirty audited data workflows and an interactive terminal workspace. The CPU is the always-available baseline; selected operations also run natively on Apple Metal, NVIDIA CUDA and, experimentally, AMD HIP. When a device or kernel is missing, work continues on the CPU, and profiler events record which device actually ran.

> **Status: 0.1.0 alpha.** The CPU path on macOS and Linux is the qualified baseline. CUDA and HIP kernels exist but are not yet qualified on hardware, and native Windows is not supported (use WSL2). See [support](docs/support.rst) for exactly what has been tested.

## Highlights

- **Faster than pandas** on every operation in our benchmark: groupby, sort, join, filter and CSV reading (1.2× to 7.5× on ten million rows).
- **Exact CSV reading.** Column types are inferred like pandas (int64, float64, text), quoted fields follow RFC 4180, and floats are parsed bit-exactly.
- **Native SQL** for common single-table queries, with automatic fallback to SQLite for everything else.
- **Pandas-compatible results** where it matters: groupby skips missing values, joins keep pandas' row order, and NaN sorts last.
- **Audited workflows** (`df.custom`) for profiling, validation, cleaning, checked joins and dataset comparison, each returning a report of what changed.
- **One API for every device:** pass `device="cpu"`, `"metal"`, `"cuda"`, `"hip"` or `"auto"`.

## Installation

Requirements: Python 3.10 or newer on macOS or Linux.

```sh
python -m pip install openkl
```

Optional integrations:

```sh
python -m pip install "openkl[cloud]"   # PyArrow, Delta Lake, Iceberg
python -m pip install "openkl[ml]"      # PyTorch, scikit-learn
python -m pip install "openkl[ray]"     # Ray
```

### Building from source

You need a C++17 compiler: the Xcode command-line tools on macOS, or a compiler, standard headers and zlib on Linux. The build installs CMake, Ninja and pybind11 automatically.

```sh
git clone https://github.com/Aksel588/openkl.git
cd openkl
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

CUDA and HIP builds need the vendor toolchain on the build machine; the `cuda` extra does not install a CUDA SDK. Details and troubleshooting are in [installation](docs/installation.rst).

Check what your build supports:

```python
import openkl as okl

print(okl.__version__)
print(okl.backend_info())
print(okl.is_metal_available(), okl.is_cuda_available(), okl.is_hip_available())
```

## Quick start

```python
import numpy as np
import openkl as okl

values = okl.array(np.arange(4, dtype=np.float32), dtype="float32", device="cpu")
print((values + values).to_numpy())

sales = okl.DataFrame({"amount": [2, 5]})
print(okl.sql("SELECT SUM(amount) AS total FROM sales", sales=sales))

events = okl.DataFrame({"customer": ["a", "a", "b"], "amount": [10, 12, 100]})
cleaned = events.custom.winsorize("amount", bounds={"amount": [0, 50]})
print(cleaned["data"]["amount"].to_list())
print(cleaned["changes"])
```

Output:

```text
[0. 2. 4. 6.]
 Index |    total (int64)
-------+-----------------
     0 |                7

[1 rows x 1 columns]
[10.0, 12.0, 50.0]
[{'row': 2, 'column': 'amount', 'before': 100, 'after': 50.0}]
```

## Usage

Load, filter, aggregate, join and query the sample data shipped in `examples/data/`:

```python
import openkl as okl

orders = okl.read_csv("examples/data/orders.csv")      # types are inferred per column
customers = okl.read_csv("examples/data/customers.csv")

paid = orders[orders["status"] == "Paid"]
revenue = paid.groupby("customer").agg({"amount": "sum"})
print(revenue.sort_values("amount_sum", ascending=False).head(3))

joined = orders.merge(customers, on="customer")
print(okl.sql(
    "SELECT region, COUNT(*) AS orders, SUM(amount) AS revenue "
    "FROM joined GROUP BY region ORDER BY region",
    joined=joined,
))
```

```text
 Index | customer (string) | amount_sum (float64)
-------+------------------+-----------------
     0 |                d |             5060
     1 |                c |             1009
     2 |                b |              445

[3 rows x 2 columns]
 Index |  region (string) |   orders (int64) | revenue (float64)
-------+------------------+------------------+-----------------
     0 |             east |                5 |             5180
     1 |            north |                7 |           1249.5
     2 |            south |                4 |              445
     3 |             west |                2 |               30

[4 rows x 3 columns]
```

Missing amounts in the file are skipped by `sum`, as in pandas. More examples:

- [`examples/11_custom_data_workflows.py`](examples/11_custom_data_workflows.py) runs all thirty custom workflows.
- [`examples/12_reusable_audited_workflows.py`](examples/12_reusable_audited_workflows.py) shows reusable cleaning pipelines, reports, checked joins and monitoring.
- [`examples/notebooks/`](examples/notebooks) and [`docs/tutorials/`](docs/tutorials) contain step-by-step notebooks.

## Performance

<p align="center">
  <img src="assets/openkl-benchmark-comparison.png" alt="Benchmark: OpenKL, Polars, DuckDB and pandas on ten million rows" width="90%">
</p>

Ten million rows (`k` int64 with 100,000 distinct keys, `v` float64), median of three runs after one warmup, every result fully materialized. Measured 2026-11-15 on an Apple M4 Pro (14 cores) with Python 3.12.2, NumPy 2.0.2, pandas 3.0.6, Polars 1.38.1 and DuckDB 1.5.6. Times in seconds; lower is faster.

| Operation | OpenKL | pandas | Polars | DuckDB |
| --- | ---: | ---: | ---: | ---: |
| groupby-sum | 0.029 | 0.098 | 0.029 | 0.042 |
| sort | 0.181 | 1.143 | 0.108 | 0.314 |
| join (10M × 100k) | 0.057 | 0.156 | 0.023 | 0.257 |
| filter | 0.008 | 0.036 | 0.007 | 0.051 |
| read_csv (252 MB) | 0.090 | 0.698 | 0.028 | 0.642 |

OpenKL is faster than pandas on every row. Polars ties OpenKL on groupby and filter and is still ahead on sort (1.7×), join (2.5×) and CSV reading (3.2×); closing that gap is the next performance milestone. Reproduce the table with:

```sh
python benchmarks/bench_vs_libraries.py --rows 10000000
```

The custom workflows are also faster than equivalent pandas code, with results checked for equality before timing (`benchmarks/bench_custom_workflows.py`). Each cell shows how many times faster OpenKL was:

| Rows | profile_data | parse_numeric | checked_merge | compare_rows |
| --- | ---: | ---: | ---: | ---: |
| 10,000 | 2.4× | 2.1× | 3.3× | 9.2× |
| 100,000 | 1.4× | 2.2× | 1.4× | 3.2× |
| 1,000,000 | 1.2× | 1.8× | 1.2× | 1.6× |

`okl.sql` runs single-table `SELECT` / `WHERE` / `GROUP BY` / `ORDER BY` / `LIMIT` queries with `SUM`, `AVG`, `MIN`, `MAX` and `COUNT` natively (0.04 s for a grouped sum on the data above). Joins, `HAVING` and expressions currently run through SQLite and are much slower. All of these measurements are in memory; see [limitations](#limitations) for data larger than RAM.

## Devices

| Device | Hardware | Platform | Status in 0.1.0 |
| --- | --- | --- | --- |
| `cpu` | Host processor | macOS, Linux | Baseline. Always available and the fallback for every other device. |
| `metal` | Apple GPU | macOS | Selected native kernels. Float32 reductions and equal-length arithmetic pass conformance checks on an Apple M4 Pro. |
| `cuda` | NVIDIA GPU | Linux with the CUDA toolkit | Selected native kernels. Hardware qualification pending. |
| `hip` | AMD GPU | Linux, experimental | Selected native kernels. Hardware qualification pending. |
| `auto` | Best available | Current host | A preference: data already placed is not moved. |

A device name is a request, not a guarantee. Use the profiler to see where work actually ran:

```python
import numpy as np
import openkl as okl

a = okl.array(np.ones(16, dtype=np.float32), dtype="float32", device="cpu")
with okl.device("cpu"), okl.profile() as session:
    result = a + a
print(result.to_numpy())
print(session.events())
```

Swap `"cpu"` for `"metal"`, `"cuda"` or `"hip"` once the matching `is_*_available()` check returns `True`. Operations without a kernel on the requested device, such as Float64 min/max or reductions over columns with nulls, run on the CPU. The custom workflows always run on the CPU. The full matrix is in [support](docs/support.rst).

## Terminal workspace

Run `openkl` in an interactive terminal to open the workspace:

![OpenKL terminal welcome screen with the wordmark, command hints and prompt](docs/images/terminal.png)

| Command | What it does |
| --- | --- |
| `/load "file.csv" name` | Load a CSV or Parquet file |
| `/save name "out.parquet"` | Write a dataset to CSV or Parquet |
| `/datasets`, `/inspect name`, `/drop name` | List, preview or remove datasets |
| `/sql SELECT …` | Run one SQL query |
| `/mode python`, `/mode sql` | Switch the input mode |
| `/device auto\|cpu\|metal\|cuda\|hip` | Choose the device for later operations |
| `/settings` | Device, mode, CPU threads, preview rows and profiling |
| `/vars`, `/history`, `/info`, `/help`, `/reset`, `/exit` | Variables, history, status, help, restart, quit |

Shortcuts: F2 settings, F3 switch Python/SQL, F4 datasets, F6 move between prompt and transcript, Ctrl+C stop a run, Ctrl+Q quit. Code runs in a local worker process that keeps variables between runs; it is not a sandbox. Full reference: [terminal](docs/terminal.rst).

Non-interactive commands for scripts:

```sh
openkl version                                     # version and build information
openkl info                                        # hardware and backend information
openkl doctor                                      # system diagnostics
openkl inspect data.csv                            # schema, row count and preview
openkl query data.csv "SELECT COUNT(*) FROM data"  # SQL on a file
openkl bench --rows 10000                          # quick reduction benchmark
```

## Features

| Area | What is included |
| --- | --- |
| Arrays | NumPy-compatible arrays with CPU, Metal, CUDA and HIP paths; LAPACK decompositions through Accelerate (macOS) or system LAPACK (Linux) |
| DataFrames | Columnar DataFrames with filtering, sorting, groupby, joins, reshaping, nulls, categoricals and decimals |
| SQL | `okl.sql` over DataFrames, `read_sql` / `to_sql`, native execution for common queries |
| I/O | Typed parallel CSV reader, Parquet, Arrow C Data Interface; Delta Lake and Iceberg via the `cloud` extra |
| Workflows | Thirty `df.custom` methods for profiling, validation, cleaning, events, comparisons and dataset splits, plus reusable pipelines, reports and monitoring |
| Larger-than-RAM CSV | `DiskDataset`: streamed, SQLite-backed queries with a bounded worker |
| Diagnostics | Outlier scores, event sessions and drift reports |
| Terminal | Interactive workspace and a scriptable CLI |

The repository also contains research modules (for example machine-learning, serving and vector-search code). They are not part of the qualified scope; see the [feature maturity map](docs/feature_maturity.rst).

## Limitations

- **Data larger than RAM** requires the explicit `DiskDataset` path, which is much slower than in-memory execution. `LazyFrame` plans are optimized but still materialize each step in memory. A streaming engine is planned: [out-of-core design](docs/out_of_core_architecture.rst).
- **SQL** joins, `HAVING` and expressions run through SQLite.
- **GPU**: CUDA and HIP are not yet qualified on hardware, and unsupported operations fall back to the CPU.
- **Platforms**: native Windows is not supported; use WSL2.
- **API**: OpenKL is pre-1.0, so minor versions may change the API. It does not aim to reproduce all of pandas.

## Documentation

| Guide | Contents |
| --- | --- |
| [Installation](docs/installation.rst) | Source builds, wheels, extras and troubleshooting |
| [Support matrix](docs/support.rst) | Dtypes, backends and what has been qualified |
| [Feature maturity](docs/feature_maturity.rst) | Baseline, experimental and research areas |
| [Custom workflows](docs/custom_workflows.rst) | `df.custom` methods and return conventions |
| [Reusable workflows](docs/reusable_workflows.rst) | Cleaning pipelines, reports, checked joins, monitoring |
| [Data diagnostics](docs/data_diagnostics.rst) | Outlier scores and event sessions |
| [Disk-backed data](docs/big_data.rst) | `DiskDataset` and memory limits |
| [Terminal](docs/terminal.rst) | The interactive workspace |
| [Workflow benchmarks](docs/workflow_benchmarks.rst) | Methodology and every measurement |
| [Release notes 0.1.0](docs/release_0_1_0.rst) | What is in this release |
| [Improvement plan](docs/improvement_plan.rst) | What was fixed and what comes next |
| [Project roadmap](docs/project_roadmap.rst) | Reliability and qualification work |
| [Repository files](docs/repository_files.rst) | What the repository contains and what `.gitignore` keeps out |
| [Licensing](docs/licensing.rst) | License and dependency inventory |
| [Security](docs/security.rst) | Threat model and reporting |

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) for build steps, tests and what a good pull request includes, and check the [improvement plan](docs/improvement_plan.rst) for open work. Every change to arithmetic, nulls, sorting or joins needs a regression test against an independent reference such as pandas or NumPy.

```sh
python -m pip install -e . pytest hypothesis pandas
python -m pytest tests/python tests/packaging -q
```

Release history is in [CHANGELOG.md](CHANGELOG.md).

## Support and security

- **Questions and bugs:** [GitHub issues](https://github.com/Aksel588/openkl/issues). Include the output of `openkl version`, your platform and a minimal reproducer.
- **Security vulnerabilities:** report them privately as described in [SECURITY.md](SECURITY.md). Please do not open a public issue.

## License

OpenKL is released under the [Apache License 2.0](LICENSE). Third-party notices are in [NOTICE](NOTICE).

Created by Aksel Aghajanyan at Aqwel AI.
