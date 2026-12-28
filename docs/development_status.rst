Development status for the current work
=======================================

This inventory describes local implementation work, not a published release or
completion of the entire 50-item roadmap. The package remains alpha and the
existing platform/backend qualifications still apply.

Implemented in this work
------------------------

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
* CPU correctness milestone: independent generated tests and regressions for
  nullable/empty/Unicode/exact-integer inputs, plus native Arrow regressions.

Defects corrected by the correctness milestone include empty Arrow stream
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

The local task 1 milestone covers the tested CPU paths and selected Metal
checks. Broader qualification remains open for the Linux and Python version
matrix, CUDA/HIP hardware, wider GPU dtype and null coverage, cancellation
and recovery under concurrent writes. No CI result is inferred from local runs.

Not implemented by this work
----------------------------

The new native batch engine in roadmap item 2 has not been implemented. Existing
``collect_batches`` support remains available with its documented restrictions.
Other pending work includes enforced allocation budgets, native spilling,
optimizer integration, broader pushdown/fusion, qualified GPU/multi-GPU paths,
additional SQL/join/window support, broader incremental statistics, distributed
qualification, public typing expansion and stable release guarantees.

Memory warnings do not enforce RAM limits. HTML reports do not provide a
hosted application. Existing research modules are not promoted to supported
production features by these changes. Eager composite-key merge remains
explicitly unsupported; use the documented checked or spill alternatives for
their supported cases.

Not needed for the next milestone
---------------------------------

No new hosted dashboard, remote service, mandatory ML framework or external
account is required to improve the CPU engine. The next priority is bounded
native batch execution with independent correctness and resource checks.
Existing experimental modules are retained; none are removed by this work.
