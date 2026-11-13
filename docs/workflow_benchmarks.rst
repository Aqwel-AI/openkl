Local CPU workflow benchmarks
==============================

Measured on 2026-11-12T14:49:51.700253+00:00. 158/158 measurements completed successfully.

Scope and method
----------------

This run covers the 30 original custom methods, three earlier diagnostics,
the eight expansion capability groups (including persistence/inspection paths),
native gather/filter/mask paths, and four result-equivalent pandas wrappers.

* Input sizes: 1000, 10000 rows; seed=2026.
* One independent call per sample; 1 warmup(s), 5 timed repetitions.
* Median and p95 wall-clock milliseconds; results are materialized before stopping the timer.
* Generation, input conversion and initial disk ingestion are outside timings.
* Disk timings include read-only query worker startup, SQL execution and exact batch diagnostics.
* Interval inputs are capped at 1000 rows per side; bootstrap inputs at 10000 rows per group, with 100 resamples.
* Artifact cases inspect/export precomputed state; source row count does not imply a new scan.
* Persistence uses buffered writes without fsync. Filesystem caches are warm.
* No GPU, process-memory, frequency-locking or cross-platform qualification is claimed.
* With 5 repetitions, p95 is a sample percentile, not a production latency guarantee.

Environment
-----------

* Python: 3.12.2 | packaged by conda-forge | (main, Feb 16 2024, 20:54:21) [Clang 16.0.6 ].
* Platform: macOS-27.2.1-arm64-arm-64bit.
* CPU identifier: arm; logical CPUs: 14. The model name may be unavailable under the sandbox.
* Native build: Release; new null-preserving extension loaded: True.
* OpenKL: 3.0.0; NumPy: 2.0.2; pandas: 3.0.6.
* Code fingerprint: ``89009df6b610add78a3246df273a41caa3d896f6ebc84d701b271c2ab33998e7`` (per-file hashes in JSON).

Selected pandas comparisons
----------------------------

Both implementations receive preconstructed inputs. The four wrappers produce
equivalent data and report fields, checked before timing. These are specific
workloads and baseline implementations, not a search over every possible pandas
formulation or evidence of universal superiority.

.. csv-table::
   :header-rows: 1

   Operation,Rows,OpenKL median ms,pandas median ms,Lower median here
   profile_data,1000,0.880,0.848,pandas 1.04x
   parse_numeric,1000,0.782,0.758,pandas 1.03x
   checked_merge,1000,1.214,1.608,OpenKL 1.32x
   compare_rows,1000,0.990,2.979,OpenKL 3.01x
   profile_data,10000,7.721,1.344,pandas 5.74x
   parse_numeric,10000,7.135,3.934,pandas 1.81x
   checked_merge,10000,10.070,2.111,pandas 4.77x
   compare_rows,10000,10.011,3.492,pandas 2.87x

3.2.0 rerun
-----------

The same seed, warmup, and five repetitions were run again on 2026-11-13
after the column-view, native profile/parser, typed key index, and single-copy
pipeline changes. This host is Python 3.10.11, NumPy 2.1.2, pandas 2.2.3,
the 3.2.0 workflow sources, Release native build, Apple M4 Pro. The result
JSON still records OpenKL 3.1.0 because the package version string was
bumped after this timing run; the timed workflow code is the 3.2.0 code.
This is not the Python 3.12/pandas 3.0.6 host that produced the table above,
so the older milliseconds are not a paired before/after. The pandas wrappers
were rerun on this host.

At 10000 rows the new medians were profile_data 2.419 ms (pandas 2.559),
parse_numeric 3.772 ms (pandas 7.247), checked_merge 6.104 ms (pandas 2.128),
and compare_rows 3.323 ms (pandas 3.284). The five-step pipeline transform
median was 25.624 ms. At 1000 rows those OpenKL medians were 0.304, 0.414,
0.689, 0.407, and 3.433 ms. At 100000 rows they were 26.271, 36.903, 67.614,
37.670, and 252.914 ms.

Against the plan's 10000-row targets, profile_data, parse_numeric, and
compare_rows met the first gate. checked_merge (6.104 ms versus 4 ms) and the
pipeline (25.624 ms versus 20 ms) did not. None of the stretch goals were met.
Distinct summaries keep an exact hash set, so memory grows with the number of
distinct values. The parser and summary release the GIL; a threaded scan was
not added because the remaining time is Python audit materialization rather
than a kernel that was shown to repay thread startup. Full records:
``benchmarks/results/custom_workflows_320/``.

Choosing a library
------------------

Read the measurements above directly: packaging audit/report workflows does not
make them automatically faster. OpenKL's custom layer offers reusable fitted
policies and integrated positional reports; much of it still materializes Python
values and copies frames. Prefer a measured alternative when its supported
operations fit the task and speed is the deciding factor. The interval candidate
scan and multi-step copying are clear targets for future native optimization.

Every measured case
-------------------

Effective rows may be smaller than the source workload. Full per-call samples,
case-specific scope descriptions, versions and errors are available in the raw artifacts.

.. csv-table::
   :header-rows: 1

   Case,Source rows,Effective rows,Median ms,p95 ms,Status
   profile_data,1000,1000,0.880,0.955,ok
   validate_rules,1000,1000,0.043,0.149,ok
   infer_contract,1000,1000,0.987,1.051,ok
   validate_contract,1000,1000,2.012,2.027,ok
   missing_patterns,1000,1000,0.325,0.386,ok
   duplicate_groups,1000,1000,0.142,0.206,ok
   normalize_text,1000,1000,1.076,1.207,ok
   parse_numeric,1000,1000,0.782,0.861,ok
   resolve_duplicates,1000,1000,0.728,0.793,ok
   rare_categories,1000,1000,1.015,1.077,ok
   winsorize,1000,1000,0.805,0.993,ok
   fill_by_group,1000,1000,1.077,1.207,ok
   session_summary,1000,1000,0.749,0.827,ok
   event_gaps,1000,1000,0.533,0.615,ok
   funnel_report,1000,1000,0.531,0.612,ok
   cohort_retention,1000,1000,0.660,0.719,ok
   interval_join,1000,1000,55.583,57.081,ok
   interval_coverage,1000,1000,0.609,0.743,ok
   categorical_drift,1000,1000,0.242,0.299,ok
   missingness_drift,1000,1000,0.227,0.286,ok
   schema_diff,1000,1000,0.021,0.041,ok
   compare_rows,1000,1000,0.990,1.035,ok
   reconcile_totals,1000,1000,0.637,0.722,ok
   change_points,1000,1000,0.355,0.415,ok
   leakage_report,1000,1000,1.946,2.073,ok
   group_split,1000,1000,4.299,4.321,ok
   time_split,1000,1000,1.264,1.340,ok
   purged_time_split,1000,1000,1.561,1.602,ok
   sample_by_hash,1000,1000,2.586,2.596,ok
   feature_health,1000,1000,0.760,0.887,ok
   sessionize,1000,1000,0.641,0.709,ok
   drift_report,1000,1000,0.739,0.857,ok
   outlier_scores,1000,1000,0.082,0.188,ok
   report.create,1000,1000,0.001,0.014,ok
   report.summary,1000,1000,0.035,0.063,ok
   report.to_json,1000,1000,0.135,0.179,ok
   report.from_json,1000,1000,0.026,0.061,ok
   report.to_html,1000,1000,0.148,0.256,ok
   report.save_json,1000,1000,0.206,0.591,ok
   report.save_html,1000,1000,0.198,0.343,ok
   pipeline.fit,1000,1000,5.943,5.996,ok
   pipeline.factory,1000,1000,5.945,6.070,ok
   pipeline.transform,1000,1000,5.262,5.276,ok
   pipeline.fit_transform,1000,1000,11.166,11.204,ok
   pipeline.explain,1000,1000,0.535,0.602,ok
   pipeline.to_json,1000,1000,1.001,1.019,ok
   pipeline.from_json,1000,1000,0.721,0.796,ok
   pipeline.save,1000,1000,1.054,1.197,ok
   pipeline.load,1000,1000,0.756,0.866,ok
   validate_unique,1000,1000,0.374,0.436,ok
   validate_foreign_keys,1000,1000,0.468,0.554,ok
   validate_required_when,1000,1000,0.184,0.294,ok
   checked_merge,1000,1000,1.214,1.308,ok
   history.create,1000,1000,0.001,0.006,ok
   history.run,1000,1000,0.963,1.072,ok
   history.explain,1000,1000,0.083,0.109,ok
   history.report,1000,1000,0.084,0.105,ok
   monitor.fit,1000,1000,0.515,0.737,ok
   monitor.factory,1000,1000,0.464,0.594,ok
   monitor.compare,1000,1000,0.306,0.400,ok
   monitor.describe,1000,1000,0.078,0.113,ok
   monitor.to_json,1000,1000,0.129,0.165,ok
   monitor.from_json,1000,1000,0.153,0.214,ok
   monitor.save,1000,1000,0.186,0.322,ok
   monitor.load,1000,1000,0.182,0.281,ok
   disk.profile,1000,1000,24.699,25.620,ok
   disk.validate_contract,1000,1000,24.593,25.563,ok
   proportion_interval,1000,1000,0.111,0.161,ok
   mean_interval,1000,1000,0.384,0.659,ok
   mean_difference_interval,1000,1000,0.708,0.827,ok
   mean_difference_interval.paired,1000,1000,0.436,0.568,ok
   native.take_mixed,1000,1000,0.025,0.104,ok
   native.take_numeric,1000,1000,0.002,0.024,ok
   native.filter_mixed,1000,1000,0.011,0.039,ok
   native.set_null_mask,1000,1000,0.007,0.056,ok
   pandas.profile_data,1000,1000,0.848,1.233,ok
   pandas.parse_numeric,1000,1000,0.758,1.078,ok
   pandas.checked_merge,1000,1000,1.608,2.087,ok
   pandas.compare_rows,1000,1000,2.979,3.501,ok
   profile_data,10000,10000,7.721,8.123,ok
   validate_rules,10000,10000,0.097,0.169,ok
   infer_contract,10000,10000,8.551,8.634,ok
   validate_contract,10000,10000,19.046,19.139,ok
   missing_patterns,10000,10000,3.406,3.471,ok
   duplicate_groups,10000,10000,1.502,1.542,ok
   normalize_text,10000,10000,10.357,10.417,ok
   parse_numeric,10000,10000,7.135,7.241,ok
   resolve_duplicates,10000,10000,6.193,6.310,ok
   rare_categories,10000,10000,8.894,8.962,ok
   winsorize,10000,10000,7.162,7.244,ok
   fill_by_group,10000,10000,9.360,9.487,ok
   session_summary,10000,10000,6.536,6.611,ok
   event_gaps,10000,10000,5.189,5.464,ok
   funnel_report,10000,10000,5.105,5.136,ok
   cohort_retention,10000,10000,6.492,6.543,ok
   interval_join,10000,1000,54.597,55.348,ok
   interval_coverage,10000,1000,0.597,0.714,ok
   categorical_drift,10000,10000,2.079,2.122,ok
   missingness_drift,10000,10000,2.063,2.085,ok
   schema_diff,10000,10000,0.022,0.050,ok
   compare_rows,10000,10000,10.011,10.055,ok
   reconcile_totals,10000,10000,5.369,5.409,ok
   change_points,10000,10000,3.584,3.616,ok
   leakage_report,10000,10000,19.160,19.480,ok
   group_split,10000,10000,38.279,38.814,ok
   time_split,10000,10000,10.511,10.621,ok
   purged_time_split,10000,10000,12.993,13.188,ok
   sample_by_hash,10000,10000,25.728,25.858,ok
   feature_health,10000,10000,5.996,6.125,ok
   sessionize,10000,10000,6.414,6.538,ok
   drift_report,10000,10000,8.550,8.718,ok
   outlier_scores,10000,10000,0.337,0.488,ok
   report.create,10000,10000,0.001,0.010,ok
   report.summary,10000,10000,0.037,0.068,ok
   report.to_json,10000,10000,0.135,0.181,ok
   report.from_json,10000,10000,0.026,0.053,ok
   report.to_html,10000,10000,0.154,0.196,ok
   report.save_json,10000,10000,0.190,0.346,ok
   report.save_html,10000,10000,0.202,0.360,ok
   pipeline.fit,10000,10000,46.160,46.443,ok
   pipeline.factory,10000,10000,46.063,46.315,ok
   pipeline.transform,10000,10000,41.401,41.513,ok
   pipeline.fit_transform,10000,10000,87.658,88.174,ok
   pipeline.explain,10000,10000,0.534,0.585,ok
   pipeline.to_json,10000,10000,0.995,1.029,ok
   pipeline.from_json,10000,10000,0.750,0.805,ok
   pipeline.save,10000,10000,1.129,1.243,ok
   pipeline.load,10000,10000,0.752,0.848,ok
   validate_unique,10000,10000,4.114,4.246,ok
   validate_foreign_keys,10000,10000,4.586,4.603,ok
   validate_required_when,10000,10000,1.543,1.610,ok
   checked_merge,10000,10000,10.070,10.288,ok
   history.create,10000,10000,0.001,0.007,ok
   history.run,10000,10000,7.378,7.464,ok
   history.explain,10000,10000,0.082,0.104,ok
   history.report,10000,10000,0.082,0.104,ok
   monitor.fit,10000,10000,3.072,3.227,ok
   monitor.factory,10000,10000,3.045,3.188,ok
   monitor.compare,10000,10000,2.328,2.644,ok
   monitor.describe,10000,10000,0.075,0.120,ok
   monitor.to_json,10000,10000,0.126,0.166,ok
   monitor.from_json,10000,10000,0.149,0.198,ok
   monitor.save,10000,10000,0.197,0.417,ok
   monitor.load,10000,10000,0.179,0.297,ok
   disk.profile,10000,10000,49.034,52.065,ok
   disk.validate_contract,10000,10000,52.948,53.737,ok
   proportion_interval,10000,10000,0.967,0.996,ok
   mean_interval,10000,10000,3.924,4.405,ok
   mean_difference_interval,10000,10000,7.671,7.977,ok
   mean_difference_interval.paired,10000,10000,4.223,4.383,ok
   native.take_mixed,10000,10000,0.166,0.201,ok
   native.take_numeric,10000,10000,0.011,0.047,ok
   native.filter_mixed,10000,10000,0.074,0.102,ok
   native.set_null_mask,10000,10000,0.019,0.049,ok
   pandas.profile_data,10000,10000,1.344,1.772,ok
   pandas.parse_numeric,10000,10000,3.934,4.280,ok
   pandas.checked_merge,10000,10000,2.111,2.927,ok
   pandas.compare_rows,10000,10000,3.492,3.973,ok

Reproduce
---------

.. code-block:: sh

   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build --target _openkl --parallel 4
   PYTHONPATH=python python benchmarks/bench_custom_workflows.py \
       --sizes 1000 10000 --repeats 5 --warmups 1 --seed 2026 \
       --output benchmarks/results/custom_workflows \
       --report docs/workflow_benchmarks.rst

Use the same Python ABI as the configured extension. This run used Python 3.12.

`Raw JSON <../benchmarks/results/custom_workflows/results.json>`_ and
`CSV table <../benchmarks/results/custom_workflows/results.csv>`_ retain all measurements.
