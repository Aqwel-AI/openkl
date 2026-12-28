# Changelog

All notable changes to OpenKL are recorded here. Versions follow [semantic versioning](https://semver.org/); before 1.0.0, minor versions may change the API.

## 0.1.0 (unreleased)

First public release. See [the release notes](docs/release_0_1_0.rst) for the supported scope and known limitations.

### Added

- Contract-version comparison and non-mutating impact previews with conservative validation-acceptance checks, per-rule failure counts and offline HTML reports.

- Opt-in mutable partition rollups with cached replacement/removal reconciliation, v1 checkpoint migration, transactional refreshes and offline refresh reports.

- Grouped mean and binary-rate lineage with denominator-aware source allocations, undefined-group handling and a pandas-checked three-metric dashboard.
- Responsive change explorer with ranked movement bars, summary cards, searchable evidence and keyboard-accessible chart drill-down.
- Visual execution reports with dependency links and per-column, post-execution memory diagnostics.

- Per-operator lazy execution reports (`analyze` and `explain(analyze=True)`) and exportable profile execution reports with detached session events.
- Explicit strict device contexts for qualified NDArray GPU arithmetic and matrix multiplication, rejecting unavailable backends and CPU fallback.
- CPU disk-backed lazy joins, grouped aggregates and sorting via `collect_batches(spill=True)`, with batch payload checks and deterministic temporary-file cleanup.
- An end-to-end revenue audit showcase exporting linked HTML, JSON and CSV artifacts, plus execution and capability documentation.

- CPU arrays, columnar DataFrames, SQL and an interactive terminal workspace.
- Selected Metal, CUDA and experimental HIP kernels, with CPU fallback recorded in profiler events.
- Thirty custom data workflows for profiling, validation, cleaning, comparisons and dataset preparation.
- Disk-backed CSV analytics through `DiskDataset`.
- Native execution for common single-table SQL (`SELECT`, `WHERE`, `GROUP BY`, `ORDER BY`, `LIMIT` with `SUM`, `AVG`, `MIN`, `MAX`, `COUNT`), with automatic fallback to SQLite.
- `benchmarks/bench_vs_libraries.py`, comparing OpenKL with pandas, Polars and DuckDB.
- File contracts, schema and row version reports, expandable HTML audits, remote Arrow scans and scan diagnostics.
- Recipe cleaning and output lineage, plus content-addressed incremental CSV and Parquet conversion.

### Changed

- Faster sort (stable radix sort), groupby, filter, join and CSV reading; see the README benchmark table.
- Joins return rows in the same order as pandas, including duplicate right keys.
- Sorting places NaN last.
- `openkl info` and the launch images describe only measured or documented capabilities.
- File renaming, casting, masking, normalization, deduplication and schema reconciliation now process batches.

### Fixed

- Preserved SQL nulls and exact integer columns through SQLite and DBAPI round trips. Lazy file scans now resolve computed columns after reading their inputs and preserve source order without a projection.
- Aligned CPU expression division and remainder with Series behavior for tested floating-point cases. Fixed signed integer remainder overflow and rejected mismatched CPU modulo column types.
- Bounded packed-column reads at the final byte. Model tensor views retain their mapping after close, and unaligned payloads use an aligned copy.

- Native Arrow import now retains empty schemas, honors sliced buffers, propagates producer errors, and releases imported resources on error paths.
- Nullable sorting, grouping, joins, arithmetic, concatenation and slices preserve missing-value semantics; right/outer joins retain unmatched same-named keys.
- Integer comparisons and grouped sum/min/max preserve exact int64 values; documented native expression/aggregate paths check overflow.
- Native expression aliases and lazy-plan inspection no longer mutate source metadata/plans. Native execution errors are no longer hidden by expression fallback.

- Pandas conversion now applies validity masks instead of exposing zero-filled null buffers; non-null numeric buffers retain zero-copy conversion.
- Batch execution handles independent limits, multi-file/Hive Parquet sources and all-null grouped aggregates. Composite join keys work with projection optimization.

- `read_csv` parsed every column as float32, corrupting large integers, decimals and text. It now infers int64, float64 or text and parses floats exactly.
- Groupby aggregates now skip missing values (NaN or null) as pandas does: `sum` of an all-missing group is 0, `mean`/`min`/`max`/`std` are NaN, and `count` counts present values. Previously one missing value made the whole group NaN.
- The workflow benchmark script did not run.
- Release checks that expected outdated version numbers.
- Row UDFs preserve column-name lookup on the CPU fallback when Numba is unavailable.

### Removed

- The `openkl paper` command, and research manuscripts, promotional images (including charts with unmeasured numbers) and internal plans from the repository.
