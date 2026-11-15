Historical 3.1.0 development notes
==================================

This document preserves an earlier development version label. The first
release is 0.1.0; this label does not identify a published release.

This release packages the current experimental library and its new audited
data workflows. It does not claim complete pandas/NumPy parity, universal
performance superiority, or execution qualification for every accelerator.

New data workflows
--------------------

* 30 ``DataFrame.custom`` operations for profiling/contracts, auditable cleaning,
  event/session analysis, dataset comparisons and reproducible ML partitions.
* Numeric distribution drift, robust outlier scores and event sessionization.
* Fitted CleaningPipeline with versioned JSON state, exact reference-statistic
  reuse, step inspection and transformation reports.
* WorkflowReport with strict JSON and escaped standalone HTML exports; frame
  exports contain metadata rather than reconstructible data buffers.
* Compound uniqueness/foreign-key/conditional requirements and size-bounded,
  cardinality-checked joins with positional unmatched/change reports.
* Workflow history, exact batch diagnostics over DiskDataset, persisted baseline
  monitors and Wilson/seeded bootstrap uncertainty intervals.

Correctness and portability
-----------------------------

* Native gathers/filters retain explicit nulls and categorical metadata; small
  integer/Float16 types and missing join indices have regression coverage.
* Native mask application preserves categorical, decimal and vector metadata.
* Arithmetic row/Series expressions have a restricted CPU fallback without
  requiring Metal or Numba. It evaluates an allowlisted AST, never Python eval.
* Generic GPU aliases select an available backend and otherwise fall back to CPU.
* Linux builds explicitly link librt for pre-glibc-2.34 shared-memory symbols,
  including manylinux_2_28 wheel environments.

Packaging and supported targets
---------------------------------

The release matrix targets CPython 3.10--3.13 on Linux x86_64/aarch64 and macOS
arm64/x86_64. Actual availability depends on the successful artifact builds.
Native Windows is unsupported because several modules require POSIX APIs and
Decimal128 compiler support; use a Linux environment such as WSL2.

Source archives include workflow examples, focused tests, documentation and
benchmark evidence. Installed-wheel smoke checks execute all 30 workflow examples,
the reusable workflow example, native validity checks and the existing CPU/SQL/
disk/CLI/terminal checks using only declared runtime dependencies.

Hosted/sanitizer functional CI explicitly disables machine-specific latency
budgets while retaining every correctness assertion and logging out-of-budget
observations. Default local native tests retain strict performance budgets.

Performance and limitations
----------------------------

These custom workflows execute eagerly on CPU and materialize selected data.
The recorded equivalent 10000-row comparisons favored pandas for profiling,
numeric parsing, checked joins and row comparisons. OpenKL currently packages
reusable policies and audit reports; speed improvements are follow-up work.
See ``workflow_benchmarks.rst`` for measured scope/results and
``performance_optimization_plan.rst`` for unimplemented optimization targets.

Bootstrap methods assume IID samples/pairs; monitoring thresholds are explicit.
Report/state checksums detect accidental corruption, not artifact authenticity.
CUDA/HIP, older OS releases and untested platform combinations remain subject
to the qualification limits in ``support.rst``.
