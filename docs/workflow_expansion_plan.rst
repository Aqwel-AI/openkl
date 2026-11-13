Workflow expansion: implementation and benchmark plan
=====================================================

Scope
-----

Extend the 30 custom workflows with the eight recommended capabilities and
fix native gather validity propagation. Preserve the existing dictionary APIs.
Keep optional data libraries out of the runtime implementation. All new
workflows have explicit CPU execution, serialization and memory boundaries.

Ordered stages
--------------

1. Native correctness: gather null masks, missing join rows, fixed-width types,
   and categorical metadata. Rebuild and test the actual extension.
2. Standard WorkflowReport: mapping-compatible results, summary, strict JSON
   and escaped standalone HTML. Never implicitly serialize entire data frames.
3. Fitted CleaningPipeline: explicit supported steps, fit/transform separation,
   versioned JSON save/load, stored category counts/bounds/group statistics,
   schema checks, and immutable fitted state during transform.
4. Relationship checks: compound uniqueness, foreign keys, conditional required
   values, plus checked joins with cardinality validation and unmatched reports.
5. Workflow history: input/output schemas, sanitized parameters, affected counts,
   timings and pipeline inspection. Explain CPU materialization honestly; do not
   pretend arbitrary custom methods are optimized lazy-engine nodes.
6. Batch diagnostics: exact row/null/numeric summaries and bounded contract
   failure examples over DiskDataset query batches. Do not claim a hard memory
   limit or exact bounded-memory distinct counting.
7. Baseline monitoring: persist reviewed baseline summaries, compare new data,
   enforce explicit drift/missingness thresholds, and report schema failures.
8. Uncertainty: Wilson binomial intervals, seeded bootstrap means and seeded
   bootstrap differences of means. State IID assumptions and resampling costs.
9. Review, documentation, examples and benchmarks: test every public path,
   inspect changes, execute all benchmark cases and publish raw measurements.

Verification and benchmarking
-----------------------------

Use tiny hand-calculated fixtures and failure cases after each stage. Cover
nulls, empty data, invalid arguments, schema changes and JSON round trips.
Avoid unrelated distributed/GPU test suites. Native changes need real rebuilt
extension checks; source changes alone do not count as native validation.

Benchmark all 30 original custom methods, the three earlier diagnostics and
the new APIs. Use seeded inputs, one warmup, repeated timings, median/p95 and
explicit input sizes. Use smaller documented workloads for quadratic joins,
HTML/JSON output, and bootstrap resampling. Include end-to-end materialization
and report costs; keep data generation out of timings. Include selected
equivalent reference implementations where fair comparisons are available.

Record Python/platform/CPU, package versions, native build mode, seed, repeat
count and errors. Publish machine-readable JSON and a readable result table.
Do not infer GPU, large-data or universal speed claims from local CPU timings.

Implementation status
----------------------

Stages 1--8 are implemented. The extension was rebuilt in Release mode and
native regression checks execute the rebuilt binary. The previous 30 dictionary
APIs remain compatible; richer report objects are opt-in or returned by new APIs.
The focused verification suite includes all additions, the earlier diagnostics,
null handling and join regression checks. The end-to-end example runs with
optional analytics imports blocked.

The benchmark runner covers 79 cases at each requested workload size, including
four pandas wrappers whose data and report outputs are checked for equivalence.
The final measured results, environment/code fingerprints and limitations are
in ``docs/workflow_benchmarks.rst`` and the JSON/CSV artifacts linked there.

Code review addressed native validity masks and dtype coverage, categorical
metadata, fitted-state reuse and atomic refits, serialization/HTML boundaries,
compound join size/cardinality checks, global batch missing rates, explicit
monitoring limits, bootstrap pairing and allocation budgets. Benchmarks are CPU
measurements, not installed-wheel or GPU qualification.

Final verification
-------------------

* Release extension build completed successfully for Python 3.12.
* 113 focused tests passed, including the optional-import-blocked example.
* 79 benchmark cases at 1000 and 10000 source rows produced 158 successful
  timing records, with one warmup and five recorded repetitions per case.
* Selected pandas outputs matched before timing; pandas was faster in the four
  selected equivalent comparisons at 10000 rows. These are workload-specific
  results, not an overall library ranking.
* Source hashes match the benchmark artifact; documentation and diff whitespace
  checks passed. No GPU, RSS/memory or installed-wheel qualification was run.
