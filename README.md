# OpenKL

OpenKL is an experimental numerical and columnar analytics library. A C++17 core runs the CPU baseline, with selected Metal, CUDA, and experimental HIP paths. Python exposes arrays, DataFrames, SQL, and an interactive terminal workspace.

[![CI](https://github.com/Aksel588/openkl/actions/workflows/ci.yml/badge.svg)](https://github.com/Aksel588/openkl/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://github.com/Aksel588/openkl/blob/main/docs/installation.rst)
[![License Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

[Status](#status) · [Why OpenKL](#why-openkl) · [Devices](#devices-and-platforms) · [Install](#install) · [Quick start](#quick-start) · [Benchmarks](#where-it-is-faster-and-where-it-is-not) · [Terminal](#terminal) · [Develop](#develop-and-report) · [FAQ](#faq)

## Status

OpenKL **3.2.0** is an experimental library. The terminal UI is versioned separately and displays `0.1.0v`.

| | |
| --- | --- |
| Qualified baseline | CPU on macOS and Linux |
| Apple GPU | Selected Metal kernels. Float32 conformance has passed on an Apple M4 Pro. |
| NVIDIA CUDA | Native kernels for selected operations. Hardware qualification is still pending. |
| AMD HIP | Experimental Linux path. Hardware qualification is still pending. |
| Windows | Native builds are unsupported. Use a Linux environment such as WSL2. |
| Custom workflows | CPU only. They do not call the GPU kernels. |

A successful import, or a GPU name on a call, does not mean that operation ran on that device. Profiler events are the record. The full matrix is in [support](docs/support.rst).

## Why OpenKL

Most analytics code has to pick a lane. A CPU dataframe library runs everywhere the language runs, and stops at the host. A CUDA library assumes an NVIDIA GPU and leaves an Apple machine on another stack. An Apple-only GPU path does not travel to a Linux server with an NVIDIA or AMD card.

OpenKL keeps those targets in one library. The same arrays, DataFrames, and SQL call a device by name: `cpu`, `metal`, `cuda`, `hip`, or `auto`. A laptop with an Apple GPU, a Linux box with an NVIDIA GPU, and a Linux box with an AMD GPU are different builds of the same project, not three products. When the requested device is missing, or the operation has no kernel there, execution continues on the CPU. Profiler events record the device that actually ran, so a GPU label on the call is not mistaken for a GPU kernel.

That coverage is the reason to start here when the work has to move between machines. Write the analysis once, keep CPU as the baseline, and turn on the GPU that the host actually has. The terminal uses the same choice: `/device cpu`, `/device metal`, `/device cuda`, or `/device hip`.

The library is still experimental. Native Windows is not a supported host. CUDA and HIP have native kernels for selected operations, and those kernels are not yet a hardware qualification. Custom data workflows stay on the CPU. The sections below say which device does what.

## Devices and platforms

OpenKL supports one host CPU and three GPU families. `auto` asks the runtime for an available device. It is a preference, not a promise that the next operation leaves the CPU.

| Device | Hardware | Where it runs | Standing in 3.2.0 |
| --- | --- | --- | --- |
| `cpu` | The host processor | macOS and Linux | Baseline. Always present, and the fallback for every other device. |
| `metal` | Apple GPU | macOS | Selected native kernels. Float32 reductions and equal-length arithmetic have passed conformance checks on an Apple M4 Pro. |
| `cuda` | NVIDIA GPU | Linux, with the CUDA toolkit installed | Selected native kernels. Compilation checks exist. Hardware execution on NVIDIA is still pending. |
| `hip` | AMD GPU | Linux, experimental | Selected native kernels, sharing the CUDA/HIP column of the support matrix. Hardware execution is pending. |
| `auto` | Whichever device the process can use | The host you are on | Used by the terminal default. Later operations follow it. Data already placed is not moved. |

Ask the installed build before relying on a GPU:

```python
import numpy as np
import openkl as okl

print(okl.backend_info())
print("metal", okl.is_metal_available())
print("cuda", okl.is_cuda_available())
print("hip", okl.is_hip_available())
```

The `cuda` extra does not install a CUDA SDK. HIP is experimental and its native CMake path targets Linux. Both need the vendor toolchain on the machine that builds or runs them.

Host platforms for the release wheels are CPython 3.10, 3.11, 3.12, and 3.13 on Linux x86_64, Linux aarch64, macOS arm64, and macOS x86_64. That list is the build matrix. It is not a claim that every combination has already passed. Recorded checks are in [support](docs/support.rst). Native Windows is unsupported because POSIX interfaces and Decimal128 still need a port. On Windows, use a Linux environment such as WSL2.

What each device can run today:

- **CPU.** Column sums, min, max, variance, arithmetic, and cumulative sums for the dtypes covered in the support matrix. Float32 and Float64 sums are native. Int32 and Int64 sums accumulate in a wider type. LAPACK decompositions use Accelerate on macOS and an optional LP64 system LAPACK on Linux. Disk-backed CSV analytics and the custom workflows run here only.
- **Metal.** Native Float32 sum, min, max, and equal-length column arithmetic, with conformance tests on Apple silicon. Float64 sum, Int64 sum, min/max outside Float32, variance outside Float32, reductions that use a validity bitmap, and cumulative sum fall back to the CPU.
- **CUDA and HIP.** Native paths exist for Float32 sum, min, max, and equal-length arithmetic, for Float64 sum, and for a wide Int64 sum. The same gaps as Metal, other than those native sums, fall back to the CPU. Calling the device name does not by itself prove the kernel ran on the GPU. Read `session.events()` or the terminal's actual-device line.

Selected Float32 array arithmetic and rank-two matrix products also have native GPU paths. Public tests cover selected Float32, Float64, Int32, and Int64 shapes on the CPU and, where the machine has it, on Metal. An unsupported dtype or layout uses the CPU path.

```python
import numpy as np
import openkl as okl

a = okl.array(np.ones(16, dtype=np.float32), dtype="float32", device="cpu")
with okl.device("cpu"), okl.profile() as session:
    result = a + a
print(result.to_numpy())
print(session.events())
```

Swap `"cpu"` for `"metal"`, `"cuda"`, or `"hip"` only after the matching `is_*_available()` check is true. The event list is the record of which device performed the work.

## Install

Python 3.10 or newer and a C++17 compiler. macOS needs the Xcode command-line tools. Linux needs a C++ compiler, standard headers, and zlib. The isolated build installs CMake, Ninja, and pybind11. Native Windows is not supported; use a Linux environment such as WSL2.

From this checkout:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

After the `v3.2.0` tag is published:

```sh
python -m pip install openkl
```

Optional extras, installed from a checkout. They are not required for arrays, the SQL example below, or the terminal.

```sh
python -m pip install ".[cloud]"   # PyArrow, Delta Lake, Iceberg
python -m pip install ".[ml]"      # PyTorch, scikit-learn
python -m pip install ".[ray]"     # Ray
```

Check the build you imported:

```python
import openkl as okl

print(okl.__version__)
print(okl.backend_info())
print(okl.is_metal_available(), okl.is_cuda_available(), okl.is_hip_available())
```

CUDA and HIP need the vendor toolchain and separate hardware qualification. The `cuda` extra does not install a CUDA SDK. HIP is experimental and its native build currently targets Linux. Details and troubleshooting are in [installation](docs/installation.rst).

## Quick start

This output was printed by the checkout on 2026-11-13. It is not a sketched result.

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

```text
array([0., 2., 4., 6.], dtype=float32)
 Index |    total (int64)
-------+-----------------
     0 |                7

[1 rows x 1 columns]
[10.0, 12.0, 50.0]
[{'row': 2, 'column': 'amount', 'before': 100, 'after': 50.0}]
```

`examples/11_custom_data_workflows.py` runs the 30 custom workflows on a six-row CPU frame. These workflows do not use the GPU kernels.

## Where it is faster, and where it is not

The numbers below are medians from `benchmarks/results/custom_workflows_320/`. The run was 2026-11-13 on an Apple M4 Pro, Python 3.10.11, NumPy 2.1.2, pandas 2.2.3, Release build, seed 2026, one warmup, five repetitions. Each cell is the full operation, including the report. The pandas side is an equivalent wrapper; converting the input is not included in its time. Lower is faster.

The result file still says OpenKL 3.1.0 because the version string was bumped after the timing run. The timed workflow code is the 3.2.0 code. This host is not the earlier Python 3.12 / pandas 3.0.6 machine, so those older milliseconds are not a paired before and after.

| Rows | Operation | OpenKL ms | pandas ms | Faster |
| --- | --- | ---: | ---: | --- |
| 1,000 | profile_data | 0.304 | 1.027 | OpenKL |
| 1,000 | parse_numeric | 0.415 | 0.979 | OpenKL |
| 1,000 | compare_rows | 0.407 | 2.224 | OpenKL |
| 1,000 | checked_merge | 0.689 | 1.171 | OpenKL |
| 10,000 | profile_data | 2.419 | 2.560 | OpenKL |
| 10,000 | parse_numeric | 3.772 | 7.247 | OpenKL |
| 10,000 | compare_rows | 3.323 | 3.284 | pandas |
| 10,000 | checked_merge | 6.104 | 2.128 | pandas |
| 100,000 | profile_data | 26.271 | 17.433 | pandas |
| 100,000 | parse_numeric | 36.903 | 69.216 | OpenKL |
| 100,000 | compare_rows | 37.670 | 14.599 | pandas |
| 100,000 | checked_merge | 67.614 | 14.152 | pandas |

OpenKL is ahead on `parse_numeric` at every measured size, and on all four operations at 1,000 rows. pandas is ahead on `checked_merge` once the table reaches 10,000 rows, and on `profile_data` and `compare_rows` at 100,000 rows. The 10,000-row `compare_rows` gap is 0.039 ms.

Two internal targets were also missed at 10,000 rows. `checked_merge` was 6.104 ms against a 4 ms gate. The five-step pipeline transform was 25.624 ms against a 20 ms gate. There is no pandas time for that pipeline. The stretch goals were not met. Method and the rest of the cases are in [workflow benchmarks](docs/workflow_benchmarks.rst).

## Terminal

This is a real session from this checkout on 2026-11-13. The wordmark and the welcome box are what `openkl` prints before the first command.

![OpenKL terminal welcome, with the wordmark, command hints, and prompt](docs/images/terminal.png)

In an interactive terminal, `openkl` opens the workspace. `openkl ui` does the same. The welcome types the OPENKL wordmark, then the command hints. Input sits in a rounded prompt. Enter runs a line. Alt+Enter inserts a newline. Tab completes commands, variables, and simple paths.

| Command | What it does |
| --- | --- |
| `/settings` | Device, Python or SQL mode, CPU threads, preview rows, profiling |
| `/load "file.csv" name` | Load CSV or Parquet |
| `/save name "out.parquet"` | Write one dataset to CSV or Parquet |
| `/datasets`, `/inspect name`, `/drop name` | List, preview, or remove a dataset |
| `/vars` | Names kept between runs |
| `/sql SELECT …` | One SQL query without changing the prompt mode |
| `/mode python`, `/mode sql` | Lasting input mode |
| `/device auto\|cpu\|metal\|cuda\|hip` | Preference for later operations |
| `/history` | Recent inputs |
| `/info`, `/help`, `/clear`, `/reset`, `/exit` | Status, help, transcript, workspace restart, quit |

F2 opens settings, F3 switches Python and SQL, F4 lists datasets, and F6 moves between the prompt and the transcript. Ctrl+C stops a run and clears that workspace. Ctrl+Q quits.

Code runs in a worker process and keeps variables between runs. `/reset` and cancellation clear variables and datasets. They do not undo files the code already wrote. `input()` and interactive subprocesses are not supported. The full reference is [terminal](docs/terminal.rst).

The same executable also has non-interactive commands for scripts:

```sh
openkl --help
openkl version
openkl info
openkl doctor
openkl paper
openkl inspect data.csv
openkl query data.csv "SELECT COUNT(*) FROM data"
openkl bench --rows 10000
```

## What is included

- CPU arrays and columnar DataFrames, plus SQL over loaded tables.
- Selected Metal, CUDA, and experimental HIP implementations. Availability is checked at runtime. Fallback is visible in profiler events.
- CSV and Parquet readers, and disk-backed CSV analytics. See [big data](docs/big_data.rst).
- Thirty custom workflows for profiling, validation, cleaning, comparisons, and dataset preparation: [custom workflows](docs/custom_workflows.rst).
- Reusable cleaning, reports, checked joins, monitoring, and uncertainty: [reusable workflows](docs/reusable_workflows.rst).
- Optional Arrow, Delta Lake, Iceberg, PyTorch, scikit-learn, and Ray integrations. An extra installs libraries. It does not qualify every operation in that area.
- LAPACK decompositions through Accelerate on macOS, or an LP64 system LAPACK on Linux. A build without LAPACK still runs the basic CPU array and disk-dataset paths and raises a clear error for decompositions.

The repository also contains research examples under `examples/`. Their presence is not a production-readiness claim.

## Documentation

| Document | Contents |
| --- | --- |
| [Installation](docs/installation.rst) | Source build, wheels, extras, troubleshooting |
| [Support](docs/support.rst) | Dtypes, backends, and what has been qualified |
| [Feature maturity](docs/feature_maturity.rst) | Core, experimental, and research areas |
| [Project roadmap](docs/project_roadmap.rst) | Reliability, performance, usability, and qualification work |
| [3.2.0 notes](docs/release_3_2_0.rst) | Workflow performance work in this version |
| [3.1.0 notes](docs/release_3_1_0.rst) | Previous public notes |
| [Terminal](docs/terminal.rst) | Interactive workspace |
| [Custom workflows](docs/custom_workflows.rst) | `df.custom` methods and return conventions |
| [Reusable workflows](docs/reusable_workflows.rst) | Cleaning, joins, monitoring, uncertainty |
| [Benchmarks](docs/workflow_benchmarks.rst) | Measurements and methodology |
| [Big data](docs/big_data.rst) | Disk-backed CSV and memory limits |
| [Diagnostics](docs/data_diagnostics.rst) | Outlier scores and event sessions |
| [Contributing](docs/contributing.rst) | Checks and release publishing |
| [Licensing](docs/licensing.rst) | License and dependency inventory |
| [Security](docs/security.rst) | Boundaries and how to report an issue |

## Develop and report

From a checkout, with a C++17 compiler installed:

```sh
python -m pip install .
python -m pip install pytest
python -m pytest tests/packaging -q
python -m pytest tests/python tests/packaging
```

The packaging check is the small gate. The broader suite includes optional integrations and tests that skip when a GPU is missing. Record skips and failures as they are. A checkout run does not replace installing a built wheel and testing that. Native build, `ctest`, and the clean-install harness are in [contributing](docs/contributing.rst).

Bugs and questions go to [GitHub issues](https://github.com/Aksel588/openkl/issues). Report a vulnerability to `security@aqwel.ai` with the version or commit, the platform, a minimal reproducer, and the impact. Leave out credentials and private datasets. The terminal worker is a local process with the user's normal permissions. It is not a sandbox. Details are in [security](docs/security.rst).

## FAQ

**Which device actually ran the operation?**

The device argument and `/device` set a preference. If that device is missing, or the operation has no kernel there, OpenKL continues on the CPU. `session.events()` and the terminal status line name the device that ran. `is_metal_available()`, `is_cuda_available()`, and `is_hip_available()` only say whether the backend can be requested.

**Do the custom workflows use the GPU?**

No. `df.custom` runs on the CPU and materializes its reports in host memory. A Metal, CUDA, or HIP device on an array does not accelerate `profile_data`, `parse_numeric`, `checked_merge`, or the cleaning pipeline.

**Why is pandas faster on `checked_merge` past 10,000 rows?**

On the 2026-11-13 Apple M4 Pro run, OpenKL was faster at 1,000 rows (0.689 ms versus 1.171 ms) and slower at 10,000 rows (6.104 ms versus 2.128 ms) and at 100,000 rows (67.614 ms versus 14.152 ms). The same pattern shows up for `compare_rows` at 100,000 rows and for `profile_data` at that size. The remaining time is Python report materialization, not a GPU kernel. Use the measured table above when speed is the reason to pick a library. The full records are in `benchmarks/results/custom_workflows_320/`.

## License

OpenKL is released under the [Apache License 2.0](LICENSE). Third-party notices are in [NOTICE](NOTICE).

Author: Aksel Aghajanyan, Aqwel AI. Source and issues: [github.com/Aksel588/openkl](https://github.com/Aksel588/openkl).
