Features and verification
=========================

OpenKL is in alpha. Support varies by platform and backend.

Analytics and data quality
--------------------------

* Interactive change reports: searchable/filterable evidence, ranked group
  movements, source-row drill-down and offline HTML/JSON exports.
* Grouped sum, average and binary-rate tracing, including denominator-aware
  allocations, null handling and undefined mean/rate changes.
* Visual execution reports: operator dependencies, host timing bars, measured
  row counts and available backend/transfer/fallback telemetry.
* Post-execution memory diagnostics: per-column known payloads, unknown sizes,
  ranked outputs and a diagnostic warning threshold.
* Opt-in mutable partition rollups: replacements/removals, unchanged-file reuse,
  transactional refreshes, checkpoint migration and refresh reports.
* DataFrame contract comparison and impact previews: conservative acceptance
  compatibility, rejected/recovered positions, per-rule impact and offline reports.
* CPU correctness checks include independent generated tests and regressions for
  nullable/empty/Unicode/exact-integer inputs, plus native Arrow regressions.

Regression tests cover empty Arrow stream
schema lifetime, sliced Arrow buffer offsets, stream errors/empty batches,
validity lost during concatenation/slicing/arithmetic, null sorting/grouping/join
keys, unmatched right/outer keys, integer comparison/aggregate precision,
expression alias mutation, hidden native execution errors and shared lazy-plan
mutation. Checked overflow applies to the documented native integer-expression
and grouped-aggregate paths; it is not yet a universal arithmetic policy.

Verification
------------

On macOS arm64 with Python 3.12, 589 targeted Python and packaging tests
passed. A separate host run passed 33 checks including the three integration
tests for Ray, Flight SQL and shared memory, the strict GPU test and CPU/Metal
parity. The combined result was 622 passes, 24 unavailable CUDA/HIP cases and
three expected pandas differences. See the coverage matrix in
``correctness.rst`` for scope and numerical comparisons.

All five available native CTest targets passed locally under AddressSanitizer
and UndefinedBehaviorSanitizer, including CPU and Metal parity. CUDA and HIP
were skipped. This run uncovered and verified fixes for packed data tail
reads and unaligned model weights. Mapped tensors now retain their backing
storage after loader closure. The ordinary Arrow import CTest passed too.

Local verification covers the tested CPU paths and selected Metal
checks. Broader qualification remains open for the Linux and Python version
matrix, CUDA/HIP hardware, wider GPU dtype and null coverage, cancellation
and recovery under concurrent writes. No CI result is inferred from local runs.

Native CPU batches
------------------

Opt-in native CPU batches support scans, filters, computed columns,
projections and limits. See execution.rst for supported expressions
and file decoding behavior. Blocking operators use the default engine.

Limitations
-----------

Memory warnings do not enforce RAM limits. HTML reports run locally.
Eager merge supports one key. For composite keys, see the checked merge
and disk-backed join options in correctness.rst.
