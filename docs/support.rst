Support and qualification
=========================

This document distinguishes implemented code paths from validated behavior.
The library is experimental. A package version, available module, successful
compiler check, or logical device label is not an all-features support promise.

Recorded validation baseline
-----------------------------

On 2026-11-15, the checkout's CPython 3.12/macOS ARM64 Python and packaging
suite recorded 880 passed, 28 skipped and 3 expected failures, with 46
warnings. A source archive was validated, built into a macOS 27.0 ARM64 wheel,
and installed in a fresh environment with its declared dependencies; the
installed-wheel smoke checks passed. That wheel used the earlier 3.2.0
development version label; the first release is version 0.1.0 and requires
its own artifact validation. The final native CTest run passed the
device runtime, CPU parity, Metal parity and comprehensive C++ tests; CUDA and
HIP parity were skipped because those devices were unavailable.
These local results do not qualify other Python versions, older macOS releases,
Linux wheels or NVIDIA/AMD execution. The release CI matrix remains necessary.

As of 2026-11-02, a CPython 3.12/macOS ARM64 wheel has been built from a source
archive and installed into a fresh environment with only declared dependencies.
Its smoke checks cover CPU arrays, GEMM, Series sum, a basic DataFrame/SQL
aggregation, CLI commands, and the terminal execution worker. Selected native
Metal conformance and public API tests have also passed on an Apple M4 Pro.

The complete repository Python run on that development environment recorded
769 passed, 28 skipped, and 3 strict expected failures, with 46 warnings. The
expected failures are the pandas deviations listed below. The native CTest run
recorded four passes and two unavailable GPU skips. These results describe the
tested inputs/environment, not every optional integration or deployment.

A Debian 12/Linux ARM64 CPython 3.12 wheel also built and passed fresh installed
CPU/SQL/CLI/UI-worker, LAPACK, and disk-dataset smoke checks. Its final
LAPACK-enabled native suite records three passes and three unavailable-GPU
skips. Installed-wheel numerical/storage regressions record 32 passes. This
native Linux wheel is not yet a manylinux-repaired wheel.

The locally built macOS wheel targets macOS 27.0/ARM64 and CPython 3.12. This
does not qualify older macOS versions or other Python versions.

CUDA 13.4.3 and ROCm 7.2.3 compilation checks exist, but there is no NVIDIA/AMD
hardware-execution qualification from that work. Windows filename-handling
tests are simulated packaging tests, not a Windows build pass. The configured
cross-platform wheel matrix must complete before claiming broader support.

The full library test suite contains substantially more functionality than
the selected artifact smoke/parity suites. A passing subset must not be
reported as a full-suite pass. Additional platform results must state their
exact environment and scope.

The comprehensive native executable includes machine-dependent performance
budgets, enforced by default. Hosted/sanitizer CI explicitly sets
``OPENKL_ENFORCE_PERFORMANCE_GATES=0``: all operations and correctness assertions
still run, and out-of-budget observations are logged rather than failing a
functional qualification on an uncalibrated runner. Strict local budget runs and
the reproducible workflow benchmark results are reported separately.

LAPACK-dependent linear algebra uses macOS Accelerate or an optional LP64
system LAPACK outside macOS. Check ``openkl.numpy.linalg.has_lapack()`` for the
installed build. Cholesky, LU, SVD, QR, symmetric eigenvalue decomposition,
inversion, and solves require this backend; missing-backend calls raise errors.
The release Linux build requires LAPACK headers/libraries at configuration.

Native decompositions currently accept nonempty 2D matrices within LAPACK's
32-bit integer dimension range. Batched decompositions are not implemented.
``eig`` supports real symmetric matrices and rejects general nonsymmetric
inputs instead of silently applying a symmetric eigensolver. The native
``eigh`` path supports triangle selection. This is not full NumPy linalg parity.

Direct tensor I/O requests cache bypass where supported. Linux alignment or
filesystem restrictions can cause a buffered fallback; telemetry reports the
actual status. Short reads raise errors, and prefetch failures propagate to
the consumer rather than returning uninitialized data.

Column reductions and arithmetic
--------------------------------

The following matrix describes ``Engine``/Series column paths. ``Native`` means
an implementation exists; it does not independently imply hardware validation.
NDArray operations have additional broadcasting/layout dispatch and must be
assessed separately.

.. list-table:: Current implementation paths
   :header-rows: 1
   :widths: 32 18 23 27

   * - Operation / dtype
     - CPU
     - Metal
     - CUDA / HIP
   * - Sum / Float32
     - Native
     - Native, conformance tested
     - Native, hardware pending
   * - Sum / Int32
     - Widened accumulation
     - Native widened partial sums
     - Native, hardware pending
   * - Sum / Float64
     - Native
     - CPU fallback
     - Native, hardware pending
   * - Sum / Int64
     - Widened accumulation
     - CPU fallback
     - Wide-integer path, hardware pending
   * - Min/max / Float32
     - Native
     - Native, conformance tested
     - Native, hardware pending
   * - Min/max / Float64, Int32, Int64
     - CPU paths
     - CPU fallback
     - CPU fallback
   * - Variance/std / Float32
     - Parallel CPU path
     - GPU operation chain; broader qualification pending
     - GPU chain; hardware pending
   * - Variance/std / Float64, Int32, Int64
     - CPU paths
     - CPU fallback
     - CPU fallback
   * - Reductions with a validity bitmap
     - Valid-value compaction
     - CPU fallback
     - CPU fallback
   * - Equal-length Float32 column arithmetic
     - Native
     - Native, conformance tested
     - Native, hardware pending
   * - Other column arithmetic combinations
     - Depends on dtype/operation
     - CPU fallback where provided
     - CPU fallback where provided
   * - Column cumulative sum
     - CPU path
     - CPU fallback
     - CPU fallback

Selected Float32 NDArray arithmetic and rank-two GEMM have native GPU paths.
Public tests cover selected Float32/Float64/Int32/Int64 shapes, broadcasting,
strides, and empty products on available CPU/Metal backends. This is not an
exhaustive dtype/operation matrix. Unsupported layouts/dtypes can fall back to
CPU; native GPU execution must be checked through traces or direct backend
tests. Empty-contraction matrix products are zero-filled without a GPU kernel.

Numerical and lifetime limits
-----------------------------

* Reduction APIs returning Python/C++ double cannot represent every Int64 sum
  exactly, even when intermediate accumulation is widened.
* Current tested compatibility behavior: empty/all-null sum and mean return
  zero; empty/all-null extrema and variance/std return NaN. Variance with
  insufficient valid observations for ``ddof`` returns NaN.
* NaN extrema propagate NaN in the tested paths. Floating-point reductions can
  differ across devices and thread counts; use operation-appropriate tolerances.
* Native batching is opt-in. Host reads, NumPy conversion, and synchronization
  boundaries must complete outstanding work. A batch is not an overlap guarantee.
* Pinned transfer pipelines remain disabled by default. Native NVIDIA/AMD
  validation, exhaustion/concurrency checks, and end-to-end overlap benchmarks
  remain required before changing that default.
* Scratch-cache limits bound cached memory, not every live allocation.

Known differences from pandas
-----------------------------

Python float lists default to Float32 and small Python integer lists default to
Int32; pass explicit NumPy Float64/Int64 input or a dtype when that width is
required. GroupBy dictionary aggregations name output columns ``<column>_<op>``.
These three deviations are tracked as strict expected failures in differential
tests, not counted as ordinary passes. Single-column GroupBy ``sum``/``mean``
return a Series; use explicit ``agg`` or a list column selection when a table
with group keys is needed.

Experimental areas
------------------

For beyond-RAM CSV workflows, see ``big_data.rst`` for the explicit
``DiskDataset`` CPU/SQLite path and its qualification limits. Eager DataFrames
and ``LazyFrame.collect`` are not guaranteed to fit within a memory budget.
Native external sort/join currently materialize intermediates; they do not
establish a general beyond-RAM execution guarantee.

Research/advanced modules include distributed computing, neural-network and
generative-model components, sparse/vector extensions, quantitative computing,
JIT/compiler transformations, serving, and specialized storage. Their presence
in the repository is an implementation inventory, not a production-readiness
claim. Each area needs its own dependency, correctness, failure-path, performance,
and platform qualification before inclusion in a stable release promise.

Performance reports should state commit, compiler/build flags, hardware,
data sizes/dtypes, residency, warmup/repeats, timing variation, and whether
transfers/allocation are included. Do not generalize local speedups to all users.
