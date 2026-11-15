Local CPU workflow benchmarks
==============================

Measured on 2026-11-15T18:11:50.469467+00:00. 158/158 measurements completed successfully.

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
* CPU identifier: Apple M4 Pro; logical CPUs: 14. The model name may be unavailable under the sandbox.
* Native build: Release; new null-preserving extension loaded: True.
* OpenKL: 0.1.0; NumPy: 2.0.2; pandas: 3.0.6.
* Code fingerprint: ``21fb35a31cd8ef51552af45d68ebbf39b609134f7991339ad7b99151ecc9327a`` (per-file hashes in JSON).

Selected pandas comparisons
----------------------------

Both implementations receive preconstructed inputs. The four wrappers produce
equivalent data and report fields, checked before timing. These are specific
workloads and baseline implementations, not a search over every possible pandas
formulation or evidence of universal superiority.

.. csv-table::
 :header-rows: 1

 Operation,Rows,OpenKL median ms,pandas median ms,Lower median here
 profile_data,1000,0.111,0.886,OpenKL 7.97x
 parse_numeric,1000,0.225,0.786,OpenKL 3.49x
 checked_merge,1000,0.266,1.705,OpenKL 6.42x
 compare_rows,1000,0.131,3.304,OpenKL 25.26x
 profile_data,10000,0.529,1.479,OpenKL 2.79x
 parse_numeric,10000,1.637,3.837,OpenKL 2.34x
 checked_merge,10000,0.664,2.292,OpenKL 3.45x
 compare_rows,10000,0.431,3.716,OpenKL 8.61x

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
 profile_data,1000,1000,0.111,0.170,ok
 validate_rules,1000,1000,0.041,0.192,ok
 infer_contract,1000,1000,0.216,0.408,ok
 validate_contract,1000,1000,1.759,1.908,ok
 missing_patterns,1000,1000,0.344,0.392,ok
 duplicate_groups,1000,1000,0.129,0.200,ok
 normalize_text,1000,1000,0.965,1.041,ok
 parse_numeric,1000,1000,0.225,0.312,ok
 resolve_duplicates,1000,1000,0.362,0.540,ok
 rare_categories,1000,1000,0.663,0.758,ok
 winsorize,1000,1000,0.435,0.526,ok
 fill_by_group,1000,1000,0.667,0.767,ok
 session_summary,1000,1000,0.444,0.574,ok
 event_gaps,1000,1000,0.273,0.365,ok
 funnel_report,1000,1000,0.244,0.337,ok
 cohort_retention,1000,1000,0.389,0.476,ok
 interval_join,1000,1000,52.874,53.450,ok
 interval_coverage,1000,1000,0.524,0.663,ok
 categorical_drift,1000,1000,0.211,0.272,ok
 missingness_drift,1000,1000,0.243,0.308,ok
 schema_diff,1000,1000,0.021,0.041,ok
 compare_rows,1000,1000,0.131,0.220,ok
 reconcile_totals,1000,1000,0.502,0.592,ok
 change_points,1000,1000,0.322,0.386,ok
 leakage_report,1000,1000,1.132,1.392,ok
 group_split,1000,1000,2.755,2.847,ok
 time_split,1000,1000,0.236,0.306,ok
 purged_time_split,1000,1000,0.328,0.414,ok
 sample_by_hash,1000,1000,1.950,2.088,ok
 feature_health,1000,1000,0.576,0.682,ok
 sessionize,1000,1000,0.665,0.795,ok
 drift_report,1000,1000,0.779,0.910,ok
 outlier_scores,1000,1000,0.090,0.193,ok
 report.create,1000,1000,0.001,0.010,ok
 report.summary,1000,1000,0.038,0.064,ok
 report.to_json,1000,1000,0.140,0.203,ok
 report.from_json,1000,1000,0.025,0.065,ok
 report.to_html,1000,1000,0.161,0.197,ok
 report.save_json,1000,1000,0.210,0.344,ok
 report.save_html,1000,1000,0.197,0.337,ok
 pipeline.fit,1000,1000,3.619,3.968,ok
 pipeline.factory,1000,1000,3.700,3.931,ok
 pipeline.transform,1000,1000,3.018,3.248,ok
 pipeline.fit_transform,1000,1000,6.396,6.937,ok
 pipeline.explain,1000,1000,0.581,0.612,ok
 pipeline.to_json,1000,1000,1.003,1.049,ok
 pipeline.from_json,1000,1000,0.782,0.824,ok
 pipeline.save,1000,1000,1.248,1.334,ok
 pipeline.load,1000,1000,0.804,0.928,ok
 validate_unique,1000,1000,0.370,0.426,ok
 validate_foreign_keys,1000,1000,0.442,0.585,ok
 validate_required_when,1000,1000,0.176,0.260,ok
 checked_merge,1000,1000,0.266,0.417,ok
 history.create,1000,1000,0.001,0.008,ok
 history.run,1000,1000,0.582,0.714,ok
 history.explain,1000,1000,0.086,0.108,ok
 history.report,1000,1000,0.093,0.124,ok
 monitor.fit,1000,1000,0.418,0.597,ok
 monitor.factory,1000,1000,0.430,0.561,ok
 monitor.compare,1000,1000,0.238,0.343,ok
 monitor.describe,1000,1000,0.076,0.114,ok
 monitor.to_json,1000,1000,0.143,0.190,ok
 monitor.from_json,1000,1000,0.158,0.219,ok
 monitor.save,1000,1000,0.189,0.348,ok
 monitor.load,1000,1000,0.195,0.284,ok
 disk.profile,1000,1000,26.142,29.010,ok
 disk.validate_contract,1000,1000,25.397,25.984,ok
 proportion_interval,1000,1000,0.083,0.182,ok
 mean_interval,1000,1000,0.336,0.502,ok
 mean_difference_interval,1000,1000,0.644,0.739,ok
 mean_difference_interval.paired,1000,1000,0.362,0.447,ok
 native.take_mixed,1000,1000,0.020,0.048,ok
 native.take_numeric,1000,1000,0.002,0.032,ok
 native.filter_mixed,1000,1000,0.012,0.047,ok
 native.set_null_mask,1000,1000,0.004,0.023,ok
 pandas.profile_data,1000,1000,0.886,1.181,ok
 pandas.parse_numeric,1000,1000,0.786,1.233,ok
 pandas.checked_merge,1000,1000,1.705,2.241,ok
 pandas.compare_rows,1000,1000,3.304,3.669,ok
 profile_data,10000,10000,0.529,0.632,ok
 validate_rules,10000,10000,0.094,0.166,ok
 infer_contract,10000,10000,1.314,1.498,ok
 validate_contract,10000,10000,16.783,17.052,ok
 missing_patterns,10000,10000,3.167,3.215,ok
 duplicate_groups,10000,10000,1.225,1.346,ok
 normalize_text,10000,10000,8.883,9.244,ok
 parse_numeric,10000,10000,1.637,1.839,ok
 resolve_duplicates,10000,10000,2.576,2.875,ok
 rare_categories,10000,10000,5.068,5.214,ok
 winsorize,10000,10000,3.417,3.611,ok
 fill_by_group,10000,10000,4.821,5.197,ok
 session_summary,10000,10000,3.177,3.439,ok
 event_gaps,10000,10000,2.447,2.675,ok
 funnel_report,10000,10000,2.111,2.378,ok
 cohort_retention,10000,10000,3.655,3.810,ok
 interval_join,10000,1000,53.273,55.650,ok
 interval_coverage,10000,1000,0.534,0.646,ok
 categorical_drift,10000,10000,1.672,1.843,ok
 missingness_drift,10000,10000,2.108,2.306,ok
 schema_diff,10000,10000,0.021,0.044,ok
 compare_rows,10000,10000,0.431,0.506,ok
 reconcile_totals,10000,10000,3.979,4.149,ok
 change_points,10000,10000,3.163,3.287,ok
 leakage_report,10000,10000,10.239,10.650,ok
 group_split,10000,10000,26.599,27.441,ok
 time_split,10000,10000,0.912,1.077,ok
 purged_time_split,10000,10000,1.652,1.917,ok
 sample_by_hash,10000,10000,19.182,19.333,ok
 feature_health,10000,10000,4.039,4.300,ok
 sessionize,10000,10000,6.337,6.557,ok
 drift_report,10000,10000,8.695,8.840,ok
 outlier_scores,10000,10000,0.345,0.514,ok
 report.create,10000,10000,0.001,0.011,ok
 report.summary,10000,10000,0.036,0.071,ok
 report.to_json,10000,10000,0.147,0.267,ok
 report.from_json,10000,10000,0.025,0.050,ok
 report.to_html,10000,10000,0.147,0.187,ok
 report.save_json,10000,10000,0.195,0.344,ok
 report.save_html,10000,10000,0.217,0.424,ok
 pipeline.fit,10000,10000,25.771,26.969,ok
 pipeline.factory,10000,10000,26.169,26.314,ok
 pipeline.transform,10000,10000,21.524,22.009,ok
 pipeline.fit_transform,10000,10000,47.925,48.571,ok
 pipeline.explain,10000,10000,0.567,0.599,ok
 pipeline.to_json,10000,10000,0.977,1.041,ok
 pipeline.from_json,10000,10000,0.724,0.770,ok
 pipeline.save,10000,10000,1.086,1.232,ok
 pipeline.load,10000,10000,0.770,0.893,ok
 validate_unique,10000,10000,3.837,4.032,ok
 validate_foreign_keys,10000,10000,4.326,4.376,ok
 validate_required_when,10000,10000,1.443,1.648,ok
 checked_merge,10000,10000,0.664,0.764,ok
 history.create,10000,10000,0.001,0.007,ok
 history.run,10000,10000,3.680,3.804,ok
 history.explain,10000,10000,0.090,0.118,ok
 history.report,10000,10000,0.094,0.122,ok
 monitor.fit,10000,10000,2.335,2.742,ok
 monitor.factory,10000,10000,2.334,2.674,ok
 monitor.compare,10000,10000,1.750,1.881,ok
 monitor.describe,10000,10000,0.085,0.137,ok
 monitor.to_json,10000,10000,0.131,0.181,ok
 monitor.from_json,10000,10000,0.156,0.212,ok
 monitor.save,10000,10000,0.204,0.329,ok
 monitor.load,10000,10000,0.199,0.356,ok
 disk.profile,10000,10000,48.828,49.229,ok
 disk.validate_contract,10000,10000,48.098,48.659,ok
 proportion_interval,10000,10000,0.639,0.803,ok
 mean_interval,10000,10000,3.236,3.690,ok
 mean_difference_interval,10000,10000,6.507,7.220,ok
 mean_difference_interval.paired,10000,10000,3.216,3.594,ok
 native.take_mixed,10000,10000,0.183,0.290,ok
 native.take_numeric,10000,10000,0.009,0.026,ok
 native.filter_mixed,10000,10000,0.075,0.112,ok
 native.set_null_mask,10000,10000,0.019,0.037,ok
 pandas.profile_data,10000,10000,1.479,1.887,ok
 pandas.parse_numeric,10000,10000,3.837,4.262,ok
 pandas.checked_merge,10000,10000,2.292,2.790,ok
 pandas.compare_rows,10000,10000,3.716,4.498,ok

Reproduce
---------

.. code-block:: sh

 cmake -S. -B build -DCMAKE_BUILD_TYPE=Release
 cmake --build build --target _openkl --parallel 4
 PYTHONPATH=python python benchmarks/bench_custom_workflows.py \
 --sizes 1000 10000 --repeats 5 --warmups 1 --seed 2026 \
 --output benchmarks/results/custom_workflows \
 --report docs/workflow_benchmarks.rst

Use the same Python ABI as the configured extension. This run used Python 3.12.

`Raw JSON <../benchmarks/results/custom_workflows/results.json>`_ and
`CSV table <../benchmarks/results/custom_workflows/results.csv>`_ retain all measurements.
