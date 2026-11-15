# Contributing to OpenKL

Thanks for helping. OpenKL is experimental, so careful, well-tested changes matter more than large ones.

## Before you start

- For anything bigger than a small fix, open an issue first to agree on the approach.
- Open work items are listed in [docs/improvement_plan.rst](docs/improvement_plan.rst).

## Build and test

You need Python 3.10 or newer and a C++17 compiler (Xcode command-line tools on macOS; a compiler, headers and zlib on Linux). Native Windows is not supported; use WSL2.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e . pytest hypothesis pandas
python -m pytest tests/python tests/packaging -q
```

Native C++ tests:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

## What a good pull request includes

- A clear description of the behaviour that changes and why.
- A regression test. Changes to arithmetic, null handling, dtype promotion, sorting or joins need an independent reference result (pandas, NumPy or a hand-computed value).
- For performance changes: before and after timings, the machine, and the command used. `benchmarks/bench_vs_libraries.py` and `benchmarks/bench_custom_workflows.py` are the standard benchmarks.
- No build output, local data or credentials. [docs/repository_files.rst](docs/repository_files.rst) explains what stays out of git.

Release and qualification rules, including what counts as evidence for a platform or GPU, are in [docs/contributing.rst](docs/contributing.rst).

## Reporting bugs and security issues

- Bugs: [GitHub issues](https://github.com/Aksel588/openkl/issues), with the output of `openkl version`, your platform and a minimal reproducer.
- Security issues: do not open a public issue. See [SECURITY.md](SECURITY.md).

By contributing you agree that your contributions are licensed under the [Apache License 2.0](LICENSE).
