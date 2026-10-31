Support and qualification
=========================

This document distinguishes implemented code paths from validated behavior.
The library is experimental. A package version, available module, successful
compiler check, or logical device label is not an all-features support promise.

Recorded validation baseline
-----------------------------

As of 2026-10-31, a CPython 3.12/macOS ARM64 wheel has been built from a source
archive and installed into a fresh environment with only declared dependencies.
Its smoke checks cover CPU arrays, GEMM, Series sum, a basic DataFrame/SQL
aggregation, CLI commands, and the terminal execution worker. Selected native
Metal conformance and public API tests have also passed on an Apple M4 Pro.

The complete repository Python run on that development environment recorded
738 passed, 28 skipped, and 3 strict expected failures, with 40 warnings. The
expected failures are the pandas deviations listed below. The native CTest run
recorded four passes and two unavailable GPU skips. These results describe the
tested inputs/environment, not every optional integration or deployment.

A Debian 12/Linux ARM64 CPython 3.12 wheel also built and passed fresh installed
CPU/SQL/CLI/UI-worker smoke checks. Linux native-suite qualification is still
being completed. This native Linux wheel is not yet a manylinux-repaired wheel.

CUDA 13.4.3 and ROCm 7.2.3 compilation checks exist, but there is no NVIDIA/AMD
hardware-execution qualification from that work. Windows filename-handling
tests are simulated packaging tests, not a Windows build pass. The configured
cross-platform wheel matrix must complete before claiming broader support.

The full library test suite contains substantially more functionality than
the selected artifact smoke/parity suites. A passing subset must not be
reported as a full-suite pass. Additional platform results must state their
exact environment and scope.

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

Research/advanced modules include distributed computing, neural-network and
generative-model components, sparse/vector extensions, quantitative computing,
JIT/compiler transformations, serving, and specialized storage. Their presence
in the repository is an implementation inventory, not a production-readiness
claim. Each area needs its own dependency, correctness, failure-path, performance,
and platform qualification before inclusion in a stable release promise.

Performance reports should state commit, compiler/build flags, hardware,
data sizes/dtypes, residency, warmup/repeats, timing variation, and whether
transfers/allocation are included. Do not generalize local speedups to all users.
