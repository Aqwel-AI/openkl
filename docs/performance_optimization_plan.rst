Performance optimization plan
==============================

Objective and measured baseline
--------------------------------

Reduce the cost of the custom workflows while preserving their existing data,
validation, null handling, precision and full audit-report semantics. Establish
parity with the selected equivalent pandas wrappers before claiming a speed win.

The recorded Release CPU run used Python 3.12.2, NumPy 2.0.2 and pandas 3.0.6.
Median times at 10000 rows, five repetitions per case:

.. csv-table::
   :header: "Task", "OpenKL ms", "pandas ms", "First milestone ms", "Stretch goal ms"

   "profile_data", 7.72, 1.34, 3.0, 1.2
   "parse_numeric with full audit", 7.14, 3.93, 4.0, 3.5
   "checked_merge with full report", 10.07, 2.11, 4.0, 1.9
   "compare_rows with full report", 10.01, 3.49, 4.0, 3.1
   "Five-step fitted pipeline transform", 41.40, "Not compared", 20.0, 10.0

These are engineering targets, not achieved results or guaranteed speedups.
The pandas baseline must be rerun beside each candidate; its timing is not a
fixed constant. Pipeline targets do not establish a competitor win without a
result-equivalent pipeline baseline.

Evidence
---------

Source inspection found:

* ``custom/_utils.py:numeric`` calls scalar_values for validation, materializing
  the whole column before obtaining its NumPy values and validity again.
* ``custom/_utils.py:gather`` materializes every copied column to check supported
  types, even when the rebuilt native take implementation handles validity.
* ``profile_data`` builds Python lists/sets and scans numeric values repeatedly
  for finite counts and ranges.
* Key validation invokes Python any/isinstance/math.isfinite per row. The join
  then builds separate frequency and row-group dictionaries.
* Parsing invokes strip, regex fullmatch, replace and float conversion per value.
* Pipeline transformations repeatedly copy complete frames and rebuild audit
  objects. Full reports also impose necessary output-allocation costs.

A separate diagnostic cProfile run executed five calls per operation at 10000
rows. Profiling counted about 495000 math.isfinite calls for profiling, 100000
per-value nonfinite checks for row comparison, and 50000 regex fullmatches for
numeric parsing. These counts identify repeated work; instrumented timings are
not comparable with the uninstrumented benchmark medians.

Raw diagnostics: ``benchmarks/results/custom_workflows/profile_baseline.txt``.
Baseline measurements/methodology: ``docs/workflow_benchmarks.rst``.

Stage 1: remove unnecessary conversions and repeated validation
---------------------------------------------------------------

Start here; this change benefits several workflows at once.

1. Separate scalar dtype/shape validation from value extraction. Unsupported
   vector/nested/decimal checks should read metadata rather than construct lists.
2. Update numeric and native gather helpers to use that metadata-only check.
3. Add a per-operation column context containing a typed buffer/view and its
   null/finite mask. Read each selected column once and reuse those values.
4. Validate integer/string keys by column type; use vectorized/native masks for
   null/nonfinite checks instead of numbers.Real checks on every scalar.
5. Keep caches local to one operation. Exposed NumPy buffers are mutable, so a
   persistent cache without mutation tracking could return stale results.

Gate: existing focused tests pass unchanged; output matches the baseline. Rerun
the four comparison cases and the pipeline, recording allocations/conversions.
Check payload/mask handling at empty sizes and with explicit bitmap nulls.

Stage 2: accelerate profiling
------------------------------

1. First use typed NumPy/native operations for counts, finite ranges and exact
   distinct counts, avoiding Python objects for numeric data.
2. Measure whether vectorization is sufficient. If not, implement a fused native
   profiling kernel collecting row/null/nonfinite counts and ranges in one pass,
   with exact distinct tracking appropriate to the dtype.
3. Profile UTF-8 strings directly from their native representation. For categorical
   columns count observed valid codes, not all declared dictionary categories.
4. Preserve exact cardinality; approximate sketches must be a separate opt-in API.

Gate: 7.72 ms -> first target <=3 ms, then attempt <=1.2 ms on this fixture.
Also measure constant, high-cardinality, all-null and mixed-column data. Native
distinct tracking can consume O(distinct values) memory; report that cost.

Stage 3: share native key indexing between comparisons and checked joins
------------------------------------------------------------------------

1. Build one typed key index for duplicate validation, frequencies and row positions.
   Reuse it for cardinality checks, unmatched records and join output sizing.
2. Return position arrays from native code; avoid Python tuples and dictionaries
   for every key. Materialize Python report records only for actual differences.
3. For compare_rows, compare aligned typed columns using masks and vectorized/native
   equality. Add fast paths for identical key ordering, with uniqueness checked.
4. For checked_merge, validate exact output size before allocation and reserve
   position/output storage once. Extend suitable native join machinery rather
   than routing all cases blindly through the current public merge wrapper.
5. Preserve composite keys, suffix errors, deterministic ordering, coalesced outer
   keys and null payloads. Existing native merge paths need qualification for these
   semantics before they can replace the custom implementation.

Gate: each operation <=4 ms first; then attempt <=1.9 ms checked_merge and
<=3.1 ms compare_rows. Never cast integer keys to float64. Cover int64/uint64
limits, mixed integer/float comparisons, nulls, skew, duplicates and large join
expansion guards. Zero-tolerance equality must remain exact.

Stage 4: parse numeric text in native code
------------------------------------------

1. Add a strict, locale-independent native numeric lexer/parser operating on the
   existing UTF-8 column buffers. Parse formatting and values together, rather
   than creating stripped/replaced Python strings for every row.
2. Start with an ASCII fast path and retain a correctness fallback for supported
   Unicode whitespace/separators. Compile-check portable parsing primitives.
3. Produce values, validity, invalid-row positions and change positions in native
   buffers; construct the public dictionaries at the reporting boundary.
4. Preserve grouping rules, decimal separators, scientific notation, overflow
   rejection and errors='raise' first-error ordering.

Gate: 7.14 ms -> <=4 ms first, then attempt <=3.5 ms with the full existing audit.
Test malformed groups, empty fields, signs, exponents, overflow, nulls, Unicode
formatting and empty columns. A lenient parser is not an equivalent optimization.

Stage 5: copy once and reuse buffers inside fitted pipelines
-------------------------------------------------------------

1. Validate input schema once and make one owned input copy for the transformation.
2. Let internal steps replace only their affected columns, keeping intermediate
   buffers inside that private working frame instead of gathering every column.
3. Invalidate per-operation contexts only for changed columns. Reuse unchanged
   column views, fitted statistics and compiled parser/normalization settings.
4. Accumulate compact change positions and before/after values, then build public
   Python audit dictionaries once. Preserve every intermediate step's audit.
5. Preserve input/result isolation. Sharing mutable buffers with caller-owned
   frames requires a defined copy-on-write/read-only contract, not a shallow-copy
   substitution that silently changes current behavior.

Gate: 41.40 ms -> <=20 ms first, then attempt <=10 ms for the same five steps and
full reports. Require fitted-state immutability and identical step reports.
Check that mutation of the returned result cannot alter caller-owned input data
under the retained copy contract.

Stage 6: scale and optimize measured native work
-------------------------------------------------

Only after measuring the preceding stages:

* Release the GIL around pure native kernels with safe buffer ownership.
* Evaluate SIMD-friendly scans and threading on sufficiently large workloads;
  measure the size at which scheduling overhead is recovered.
* Benchmark string/numeric and low/high-cardinality inputs separately. Dictionary
  encoding may benefit repeated labels; it must not change output semantics.
* Keep the CPU path as the baseline. GPU work is a separate experiment requiring
  transfer/setup-inclusive comparisons and hardware qualification.
* Add optional summary/no-audit modes only as explicit APIs. Benchmark them
  separately against equally reduced competitor output; do not replace full-audit
  results in the existing comparisons.

Verification after every stage
--------------------------------

1. Run the current 113 focused tests plus regressions needed for the changed
   algorithm, including nulls, numeric boundaries, positional ordering and empty
   inputs. A speed gain with different outputs does not pass.
2. Compare data, masks, dtypes and all report fields against the retained reference
   behavior. Rebuild the native extension when C++/bindings change.
3. Rerun the same seeded Release CPU benchmarks with generation/conversion outside
   timing and identical output scopes. Run tests separately from timing.
4. Measure 1000, 10000 and 100000 rows; add million-row cases where the documented
   output/memory budget permits. Report resource-limited omissions explicitly.
5. Add multiple distributions: null rates, key cardinality/skew, changed-row rates
   and malformed numeric text. Avoid optimizing only the original fixture.
6. For final comparisons use multiple fresh process runs and at least ten timed
   samples per run. Record median/p95, environment, native mode and code hashes.
7. Measure whole-process peak RSS in dedicated per-case processes with equivalent
   setup. If using tracemalloc, label it Python-only allocation tracking, not total
   native/process memory.
8. Run the complete 79-case workflow suite before accepting the final change to
   detect regressions outside the four comparison tasks.

Acceptance criteria
---------------------

First milestone: materially reduce the four gaps and halve the fitted pipeline
time without changing their defaults or full reports. Final speed claims require
consistently lower end-to-end latency against the rerun equivalent baseline,
with a predeclared 10% improvement margin across independent runs. Report wins,
ties, losses and memory tradeoffs by workload, rather than claiming a universal
OpenKL advantage. The margin is a practical gate, not a statistical significance
test; inspect variability and uncertainty before making a strong public claim.

Recommended implementation order: Stage 1 -> profiling -> shared key indexing
and row comparison/joins -> numeric parser -> pipeline fusion -> scale tuning.

Implementation recorded for 3.2.0
---------------------------------

Stages 1--5 are in the custom workflow code. Stage 6 releases the GIL around
``workflow_column_summary`` and ``parse_numeric_text``. Threading and a
no-audit mode were not added. The 2026-11-13 Apple M4 Pro rerun, which is a
different host from the baseline table above, met the 10000-row first gates
for profile_data (2.419 ms), parse_numeric (3.772 ms), and compare_rows
(3.323 ms). checked_merge (6.104 ms) and the five-step pipeline transform
(25.624 ms) missed their first gates. Stretch goals were not met. See
``workflow_benchmarks.rst`` for the rerun conditions and the pandas numbers
measured beside this code.
