<h1 align="center">OpenKL</h1>

<p align="center">
  <strong>One dataframe and SQL API across the CPU and Apple, NVIDIA and AMD GPUs.</strong>
</p>

<p align="center">
  <a href="https://github.com/Aqwel-AI/openkl/actions/workflows/ci.yml"><img src="https://github.com/Aqwel-AI/openkl/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/openkl/"><img src="https://img.shields.io/pypi/v/openkl" alt="PyPI"></a>
  <a href="#installation"><img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10 and newer"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-green" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/status-alpha-orange" alt="Status: alpha">
</p>

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#usage">Usage</a> ·
  <a href="#working-with-data-files">Data files</a> ·
  <a href="#performance">Performance</a> ·
  <a href="#devices">Devices</a> ·
  <a href="#terminal-workspace">Terminal</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="#contributing">Contributing</a>
</p>

---

OpenKL is a columnar analytics library for Python, built on a C++17 core. It combines arrays, DataFrames and SQL with tools for inspecting data, validating pipelines and explaining results. Use it from Python or its interactive terminal workspace.

The CPU is the baseline backend. Selected operations can also run on Apple Metal, NVIDIA CUDA and experimental AMD HIP backends. When an operation has no supported device kernel, OpenKL falls back to the CPU; profiler events show where it ran. By default, CPU fallback is allowed. An explicit strict device context rejects unsupported compute instead.

> **Status: 0.1.0 alpha.** The CPU path on macOS and Linux is the qualified baseline. CUDA and HIP kernels exist but are not yet qualified on hardware, and native Windows is not supported (use WSL2). See [Devices](#devices) and [Limitations](#limitations) for the current scope.

## Why OpenKL?

- **Benchmarked against pandas, Polars and DuckDB** on seeded groupby, sort, join, filter and CSV workloads, with result checks before timing. Relative speed depends on the operation, device, data shape and machine; see the measured results below.
- **Exact CSV reading.** Column types are inferred like pandas (int64, float64, text), quoted fields follow RFC 4180, and floats are parsed bit-exactly.
- **SQL over DataFrames** with native execution for supported queries and SQLite fallback for other queries.
- **Pandas-compatible results** where it matters: groupby skips missing values, joins keep pandas' row order, and NaN sorts last.
- **Audited workflows** (`df.custom`) for profiling, validation, cleaning, checked joins and dataset comparison, each returning a report of what changed.
- **Device selection:** request `"cpu"`, `"metal"`, `"cuda"`, `"hip"` or `"auto"`; kernel coverage varies by device.

## Installation

Requirements: Python 3.10 or newer on macOS or Linux.

Source builds require a C++17 compiler. Prebuilt wheels are produced for
CPython 3.10–3.13 on Linux x86_64/aarch64 and macOS x86_64/arm64; see the
[support policy](docs/API_STABILITY.rst#tested-platforms) for what CI tests and
which backends are qualified. Native Windows is not supported.

```sh
python -m pip install openkl
```

Optional integrations include PyArrow for the data-file APIs:

```sh
python -m pip install pyarrow            # CSV and Parquet file utilities
python -m pip install "openkl[cloud]"   # PyArrow, Delta Lake, Iceberg
python -m pip install "openkl[ml]"      # PyTorch, scikit-learn
python -m pip install "openkl[ray]"     # Ray
```

### Building from source

You need a C++17 compiler: the Xcode command-line tools on macOS, or a compiler, standard headers and zlib on Linux. The build installs CMake, Ninja and pybind11 automatically.

```sh
git clone https://github.com/Aqwel-AI/openkl.git
cd openkl
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

CUDA and HIP builds need the vendor toolchain on the build machine; the `cuda` extra does not install a CUDA SDK. See the installation instructions above.

Check what your build supports:

```python
import openkl as okl

print(okl.__version__)
print(okl.backend_info())
print(okl.is_metal_available(), okl.is_cuda_available(), okl.is_hip_available())
```

## Quick start

```python
import numpy as np
import openkl as okl

values = okl.array(np.arange(4, dtype=np.float32), dtype="float32", device="cpu")
print((values + values).to_numpy())

sales = okl.DataFrame({"amount": [2, 5]})
print(okl.sql("SELECT SUM(amount) AS total FROM sales", sales=sales))

events = okl.DataFrame({"customer": ["a", "a", "b"], "amount": [10, 12, 100]})
cleaned = events.custom.winsorize("amount", bounds={"amount": [0, 50]})
print(cleaned["data"]["amount"].to_list())
print(cleaned["changes"])
```

Output:

```text
[0. 2. 4. 6.]
 Index |    total (int64)
-------+-----------------
     0 |                7

[1 rows x 1 columns]
[10.0, 12.0, 50.0]
[{'row': 2, 'column': 'amount', 'before': 100, 'after': 50.0}]
```

## Usage

Load, filter, aggregate, join and query the sample data shipped in `examples/data/`:

```python
import openkl as okl

orders = okl.read_csv("examples/data/orders.csv")      # types are inferred per column
customers = okl.read_csv("examples/data/customers.csv")

paid = orders[orders["status"] == "Paid"]
revenue = paid.groupby("customer").agg({"amount": "sum"})
print(revenue.sort_values("amount_sum", ascending=False).head(3))

joined = orders.merge(customers, on="customer")
print(okl.sql(
    "SELECT region, COUNT(*) AS orders, SUM(amount) AS revenue "
    "FROM joined GROUP BY region ORDER BY region",
    joined=joined,
))
```

```text
 Index | customer (string) | amount_sum (float64)
-------+------------------+-----------------
     0 |                d |             5060
     1 |                c |             1009
     2 |                b |              445

[3 rows x 2 columns]
 Index |  region (string) |   orders (int64) | revenue (float64)
-------+------------------+------------------+-----------------
     0 |             east |                5 |             5180
     1 |            north |                7 |           1249.5
     2 |            south |                4 |              445
     3 |             west |                2 |               30

[4 rows x 3 columns]
```

Missing amounts in the file are skipped by `sum`, as in pandas. More examples:

- [`examples/11_custom_data_workflows.py`](examples/11_custom_data_workflows.py) runs all thirty custom workflows.
- [`examples/12_reusable_audited_workflows.py`](examples/12_reusable_audited_workflows.py) shows reusable cleaning pipelines, reports, checked joins and monitoring.
- [`examples/notebooks/`](examples/notebooks) contain step-by-step notebooks.

## Explain a change between snapshots

Use `df.custom.trace_grouped_sum` to trace a filter, inner many-to-one checked
join and grouped sum using explicit source keys. The report includes grouped
totals, contributing source keys and rows excluded at each stage.
`df.custom.compare_traces(before, after)` shows changed totals and source rows.
The [sales example](examples/13_explain_revenue_change.py) checks both snapshots
against pandas and explains exactly why each order joined, was filtered out, or
lost its match.

```sh
PYTHONPATH=python python examples/13_explain_revenue_change.py
```

For a complete CSV-to-audit walkthrough, run:

```sh
PYTHONPATH=python python examples/15_revenue_audit_showcase.py --output /tmp/revenue-audit
```

Open `/tmp/revenue-audit/index.html` to inspect validation failures, rejected
orders, grouped totals, source-row explanations and execution reports. Both
snapshots are checked independently against pandas. The script requires pandas.

- Use `df.custom.split_contract(contract)` to get accepted rows in `data`,
  rejected rows in `rejected`, and the associated rule failures. A batch-level
  violation rejects the whole batch.
- Use `df.custom.join_historical` with entity keys, a prediction cutoff, event
  time and availability time to build historical features. Both times must be
  at or before the cutoff.
- Create `okl.PartitionRollup(by="region", value="amount")` and call
  `refresh(paths)` with the complete file list after appending Parquet files.
  The result includes grouped sums and non-null counts. This uses PyArrow.
  Call `save(path)` and `PartitionRollup.load(path)` to resume in another
  process. Set `allow_updates=True` when creating the rollup to reconcile
  replaced or removed files using cached per-partition aggregates. Unchanged
  files are reused. Append-only checks remain the default. Refresh reports
  include added, updated, removed and reused files, changed groups, and an
  offline HTML view via `report.to_html("refresh.html")`.
  Run `examples/17_incremental_partition_refresh.py --output /tmp/partition-refresh`
  for a pandas-checked demonstration.
- Use `with session.stage("name"):` inside `okl.profile()` and call
  `session.workflow_report()` after the session to see wall time, recorded
  devices, fallback reasons, and transfer timing when available. The sales
  example's `--compare-devices` flag measures upload, addition and readback
  on CPU and, when available, Metal.
  Export `session.execution_report().to_html("execution.html")` for stage timing
  bars and expandable backend, transfer and fallback telemetry. For a lazy query,
  `query.analyze(device="cpu").to_html("query.html")` adds linked operator inputs,
  measured row counts and output buffer sizes. Both views work offline.
  Pass `memory_warning_bytes=64 * 1024 * 1024` to `analyze` to flag large
  measured outputs and see per-column payloads, unknown sizes, and batch/spill
  suggestions. This is a diagnostic threshold after execution, not a RAM limit.

### Explain averages and conversion rates

Use `df.custom.trace_grouped_metric(..., aggregation="mean")` for average
values or `aggregation="rate"` for numeric 0/1 rates. Compare snapshots with
`df.custom.compare_traces(before, after)` and export with `.to_html("changes.html")`.
The explorer includes ranked change bars, source evidence, and denominator
changes. Raw source values remain separate from each row's metric allocation.
Missing/all-null averages and rates have undefined deltas rather than zero.

Try the complete, pandas-checked dashboard:

```sh
PYTHONPATH=python python examples/16_metric_change_explorer.py --output /tmp/metric-explorer
```

Open `/tmp/metric-explorer/index.html` to investigate revenue, average order
value and conversion rate. See [metric attribution](docs/file_workflows.rst)
for allocation semantics, null handling and sharing controls.

### Preview contract changes

Use `df.custom.compare_contracts(before, after)` to identify potential breaking
validation changes without inspecting data. Use
`df.custom.preview_contract_change(before, after)` to see newly rejected or
recovered row positions and failure counts by rule. Export either report with
`.to_html("contract-changes.html")` or `.to_json("contract-changes.json")`.
The preview keeps the data and contract definitions unchanged.

Run `PYTHONPATH=python python examples/18_contract_evolution.py --output /tmp/contract-evolution`
for restrictive, relaxed and required-column scenarios checked against pandas.
Compatibility describes validation acceptance; downstream schema expectations
and future-data compatibility need separate review.

## Review matches and validate data

Use `fuzzy_join_review` when two sources name the same entity differently.
It ranks candidates inside exact blocks and explains each score. Only
explicitly approved pairs are joined. An approval can be saved to JSON and
reapplied by stable ID. If its reviewed name or block changes, it is flagged
for review again.

```sh
PYTHONPATH=python python examples/14_review_company_matches.py --output match-review
openkl validate orders.csv orders-contract.json --json
```

The [company matching example](examples/14_review_company_matches.py) saves
an approval mapping and an expandable HTML audit. In a notebook, put a
`compare_traces` result in the last cell expression to inspect groups and
source rows. Export a comparison with `comparison.to_html("changes.html")`
to explore it offline: search groups or displayed source evidence, filter status
transitions, and expand before/after filter and join outcomes. Each group shows
its total change and contribution deltas for each transition, including rows
omitted by the example limit. A row that moves groups contributes a removal
from its old group and an addition to its new group.

Use `max_examples=25` to limit displayed rows per group and transition; search
covers only those displayed examples. Use `show_keys=False, show_values=False`
to omit source and joined-row keys and row contributions from HTML. Group labels
and aggregate totals remain visible. Exported HTML needs no server or network;
search and filter controls require JavaScript. Expandable evidence remains
readable when JavaScript is disabled or a notebook blocks scripts.

| Need | API |
| --- | --- |
| Find or preview join keys | `df.custom.discover_join_keys(right)` samples possible single-column keys. `df.custom.join_preview(right, on)` reports exact output size before expanding rows. |
| Replay a pipeline | Pin local CSV or Parquet files with `okl.DatasetManifest.capture(root, inputs)`, then save and run an `okl.DatasetRecipe`. It checks input fingerprints before and after replay. |
| Inspect cleaning choices | `CleaningPipeline.preview(frame)` shows changes without fitting the original pipeline. Compare two fitted pipelines with `pipeline.compare(other, frame, keys=...)`. |
| Handle source schema changes | `df.custom.suggest_column_renames(reference)` proposes pairs based on sampled overlap. `df.custom.normalize_missing_tokens` replaces configured text sentinels in selected columns. |
| Compare a pandas migration | `df.custom.compare_pandas(reference, keys=...)` reports shape, schema, and value differences. |
| Explain a rate change | `after.custom.explain_mean_change(before, by=..., value=...)` separates within-group changes from changes in group sizes. Pass a numeric 0/1 column for a rate. |
| Reuse metric definitions | `definition = df.custom.define_metric("conversion", value="converted", aggregation="rate", by="region")`; pass it to `another_df.custom.evaluate_metric(definition)`. |
| Render change contributions | `after.custom.contribution_chart(before, by="region", value="revenue")` returns a report containing a self-contained HTML waterfall and linked group evidence. |
| Build model features | Fit with `train.custom.fit_features([...], categorical=[...])`, then reuse the returned recipe through `production.custom.transform_features(recipe)`. |
| Check feature parity | `train.custom.compare_feature_parity(production, by="entity_id", features=[...])` reports shared coverage and feature mismatches. |
| Evaluate model slices | `df.custom.evaluate_slices("prediction", "label", by=["region"], task="classification")` reports accuracy and sample counts. |
| Inspect event sequences | `df.custom.match_event_sequences("event", "time", ["signup", "payment"], by="user", within=7)` returns matched row positions and durations. |
| Plan a backfill | `df.custom.plan_backfill(["raw_events"], dependencies)` lists downstream outputs and affected partitions. |
| Select top rows | `df.custom.top_k("revenue", 20)` selects the largest values with bounded selection. |
| Exchange Arrow batches | `openkl.storage.to_arrow_batches(df, batch_size=65536)` yields RecordBatches; `from_arrow_batches` restores one OpenKL frame per batch. |
| Use DuckDB SQL | `df.custom.query_duckdb(connection, "select ... from openkl_input")` hands off through Arrow and returns an OpenKL frame. |
| Inspect pandas conversion | `df.custom.pandas_conversion_diagnostics()` reports dtype changes and likely copy causes during conversion. |
| Run native SQL joins | `okl.sql("SELECT a.category, SUM(b.amount) AS total FROM a JOIN b ON a.id = b.id GROUP BY a.category HAVING total > 0", a=..., b=...)` executes supported qualified inner joins and HAVING predicates in OpenKL's native path. |
| Resume batch processing | `ResumableBatchJob` and `process_batches` checkpoint successful batch signatures and report progress. |
| Publish validated outputs | `publish_atomic_directory(path, producer, validate=...)` publishes a staged output only after validation passes. |
| Stream lazy plans | `lazy.collect_batches(batch_size=...)` streams supported scans, filters, projections, limits, and basic grouped aggregates. |
| Write a lazy Parquet result | `openkl.storage.write_lazy_parquet(lazy, path, batch_size=...)` writes batches to one Parquet file. |
| Cap a streamed query batch | `lazy.collect_batches(memory_budget_bytes=...)` raises a clear error if a materialized batch exceeds the cap. |
| Share a lazy scan | `LazyFrame.collect_shared(plan_a, plan_b)` reuses their shared plan node. |
| Partition a large join | `df.custom.partitioned_merge(other, keys, max_partition_rows=...)` caps intermediate checked joins and detects hot-key skew. |
| Extend expressions | Register a vectorized function with `openkl.register_expression_plugin`, then use `openkl.plugin_expr` in lazy plans or `df.custom.apply_expression_plugin` eagerly. |
| Start a domain contract | `domain_rule_pack("orders")` returns an editable contract template for `validate_contract`. |
| Estimate a statistic | `df.custom.weighted_summary` gives weighted means and quantiles. `df.custom.bootstrap_interval` estimates an interval for a user-supplied statistic. |
| Audit training data | `join_historical(..., max_age={...})` flags late, expired, and missing values. Use `label_event_window` and `rolling_time_splits` to prepare labels and backtests. |
| Process file batches | `okl.profile_file` estimates distinct counts, frequent values, and percentiles. `okl.write_validated_parquet` writes accepted and rejected rows to separate files. |
| Work with nested event data | `okl.scan_jsonl_batches` reads JSON Lines against an explicit Arrow schema. `okl.write_partitioned_parquet` writes a Hive-partitioned dataset with a row limit per file. |

File batch APIs use PyArrow. JSON Lines scanning requires a PyArrow build
with `pyarrow.json.open_json`.

## Validate related tables and inspect events

- Use `validate_relationships` for foreign-key and grouped-total checks.
  `apply_validation_budgets` decides whether each rule warns, quarantines rows,
  or fails the batch.
- Use `range_join` to assign values to non-overlapping bands and
  `nearest_geo_join` to attach the nearest coordinate within a distance limit.
  For duplicate entities, `cluster_duplicate_entities` proposes clusters and
  `canonical_entities` selects each field with source provenance.
- Use `inspect_sessions` to compare session timeouts, `time_in_state` to measure
  completed and open intervals, or `audit_local_times` to inspect ambiguous and
  nonexistent timestamps in an IANA time zone.

## Compare experiments, cohorts, and time windows

Use `review.assign_one_to_one()` to resolve conflicting fuzzy candidates
within a block. Review the proposed pairs before passing them to
`review.approve(...)`.

| Workflow | API |
| --- | --- |
| Compare binary A/B results | `df.custom.analyze_binary_experiment` reports rates, differences, an interval, and a sample allocation check. |
| Compare cohorts and funnel paths | `df.custom.compare_cohorts` labels partial periods separately from zero retention. `df.custom.flexible_funnel` supports named paths, optional steps, and time limits. |
| Align reporting periods | `okl.BusinessCalendar` supports custom weekdays, holidays, and fiscal periods. `calendar.compare_periods` aligns periods by observed business-day counts. |
| Work with irregular events | `df.custom.fill_time_gaps` marks observed, interpolated, and carried-forward values. `df.custom.rolling_time_summary` computes elapsed-time counts, sums, and means. |

## Working with data files

`openkl.files` provides inspection and batch scanning for local CSV and Parquet
files. Format detection and file fingerprinting use OpenKL’s C++ extension;
Arrow handles data scanning and processing in native code. Install PyArrow to
use the data-reading functions. `read` and `preview` return Arrow tables;
`read_batches` and `search_rows` yield Arrow record batches. For example:

```python
import openkl as okl
import pyarrow.dataset as ds

info = okl.files.inspect("sales.parquet")
for batch in okl.files.search_rows(
    "sales.parquet", expression=ds.field("amount") > 100,
    columns=["amount"],
):
    print(batch.num_rows)

quality = okl.files.check_quality("sales.parquet", keys=["order_id"])
combined = okl.files.read_many(["january.parquet", "february.parquet"])
okl.files.merge(["january.parquet", "february.parquet"], "combined.parquet")
okl.files.split("sales.parquet", "sales_parts", rows=100_000)
okl.files.convert("sales.csv", "sales.parquet")
okl.files.filter_to_file("sales.parquet", "large_sales.parquet",
                         filter=ds.field("amount") > 100)
```

`read_many` requires identical schemas and loads the combined result into memory.
`merge` requires identical schemas and streams inputs in order to a new file.
`split` streams rows in input order into a new directory with a row limit per
file; its parent must support hard links, and the output may be visible while
files are being published.
`convert` streams CSV or Parquet batches to a new CSV or Parquet file and
refuses to overwrite an existing destination; publishing requires hard-link
support in the destination directory. `compare_schema` reports added and missing
columns and type changes relative to the first file. `filter_to_file` streams
matching rows to a new file. `validate(path, schema=...)` compares the Arrow
schema and scans matching files for read errors; it does not enforce business
rules or nullability. `partition` writes Hive-partitioned Parquet, `explain_scan`
shows Parquet pruning candidates, and `inspect_outliers` reports IQR-based
outliers for one numeric column; its floating-point fences may lose precision
for large integers. `normalize` applies explicit text trimming and lowercasing.
`mask_columns` applies explicit null or constant masks; masking selected
columns does not guarantee anonymity. `find_duplicates(..., return_rows=True)`
returns full duplicate rows, and `reconcile_schema` combines files using
explicit union/exact column and safe/exact type policies. These operations
materialize data in memory. `extract_errors` writes accepted and
rejected Parquet files and returns row-level reasons for null, range, and
allowed-value checks; it materializes the input and errors in memory.
`check_encoding` validates UTF-8 and detects common BOMs; `convert_encoding`
converts text using explicitly supplied encodings. `estimate_output_size`
extrapolates from initial rows and may not represent the entire file;
`benchmark` reports a single scan and process lifetime peak memory, not a
cross-library comparison. `repair_csv` explicitly skips rows with incorrect
field counts and reports them; it does not repair arbitrary quoting errors.
`detect_sensitive_columns` suggests columns using names and sampled email-like
values and is not an exhaustive privacy check. Parquet `check_integrity` can
optionally verify page checksums when present.

Use `list_files`, `summarize_folder`, `infer_schema`, `compare_schema`,
`check_compatibility`, and `find_corrupt` to inspect inputs. `checkpoint` and
`changed_files` use SHA-256 content hashes; provide the current file list to
`changed_files` to detect additions. `profile` delegates to OpenKL's existing
file profiler. `find_duplicates` and the optional duplicate check in
`check_quality` load selected keys into memory. File utilities also include
`inspect_nulls`, `inspect_cardinality`, `column_stats`, `check_integrity`,
`create_manifest`, `check_constraints`, `audit`, `rename_columns`, `cast_columns`, `sort_to_file`,
`aggregate_to_file`, `join_to_file`, `compress`, and `sample`. Cardinality,
numeric statistics, sampling, column transforms, sorting, aggregation, and
joins materialize their selected input in memory. `compress` writes Parquet
with a selected codec. `check_constraints` supports per-column `not_null` and
`unique`, `min`, `max`, and `allowed` rules; uniqueness, ranges, and allowed
checks ignore nulls, and NaN
does not fail range comparisons. `compare_data` and `deduplicate`
require non-null, hashable keys (and finite floating-point keys), and
materialize their inputs in memory. `audit` combines integrity, schema,
nulls, numeric statistics, and optional constraints. Format detection recognizes
Parquet magic bytes and CSV by its extension; it does not validate the entire
file. No performance advantage over other Arrow-based tools is implied.

## Import files with explicit schemas

Use `read_csv_schema` when column types and error handling matter. The report
contains the accepted DataFrame in `data`, rejected records in `rejected`, and
cell errors converted to nulls in `coerced`. Rejections include the source
file, logical record number, physical lines, and the raw record.

```python
import openkl as okl

report = okl.read_csv_schema(
    "orders.csv",
    {"id": "int64", "amount": "float64", "day": "timestamp"},
    delimiter=";", decimal=",", thousands=".", date_format="%d/%m/%Y",
    malformed="quarantine", invalid="quarantine",
)
orders = report["data"]
```

- `read_parquet_reconciled(paths)` aligns evolving scalar schemas, fills
  missing columns with typed nulls, and reports each file's casts and missing
  columns. Use `columns_policy="exact"` or `type_policy="exact"` to reject changes.
- `preview_parquet_pruning(path, filters=[("amount", ">", 100)])` reports which
  files and row groups the scanner plans to skip. Candidate row counts come
  from Parquet metadata before row-level filtering.
- `read_parquet_fields(path, ["customer.address.city"])` reads selected scalar
  leaves and returns them as dotted columns.
- `read_sql_batches(query, connection, schema={"id": "int64"}, params=...)`
  yields typed frames from a caller-owned DB-API connection.
- `read_excel_sheets(path, sheets=["Sales"], ranges={"Sales": "B2:E100"})`
  returns a frame per sheet. Set `header_rows` for headers below the first
  selected row. XLSX imports also require `openpyxl`.

These readers use PyArrow. The default `read_csv` still uses OpenKL's native
inference path.

## Testing utilities

The `openkl.testing` module provides `assert_frame_equal` for scalar
DataFrames and `make_data_fixture` for seeded snapshots with nulls, duplicate
IDs, group skew, and schema changes.

## Inspect execution and control fallback

```python
query = events.lazy().groupby("customer").agg({"amount": "sum"})
report = query.analyze(device="cpu")  # executes once; result is report["data"]
report.to_json("query.json")
report.to_html("query.html")
print(query.explain(analyze=True, device="cpu"))  # executes another measurement

# Requires the requested backend to be available and a supported native kernel.
with okl.device("metal", strict=True):
    a = okl.array([1, 2], dtype="float32", device="metal")
    print((a + a).to_numpy())
```

Query reports include per-node input/output rows, host wall time, numeric output
buffer sizes and recorded device/fallback events. Unknown measurements stay
unknown; output size is not peak memory. `session.execution_report()` exports
array/workflow events and named stages, including events outside stages.

Strict GPU mode qualifies NDArray array-array arithmetic and 2-D float32 matrix
multiplication; other compute methods conservatively raise. Transfers and
readback remain allowed. See the [execution guide](docs/execution.rst) and
[capability matrix](docs/CAPABILITIES.rst) for the exact scope.

## Stream blocking operations through disk

```python
query = (okl.scan_parquet("orders.parquet")
         .join(okl.scan_parquet("customers.parquet"), on="customer")
         .groupby("region").agg({"amount": "sum"}))
batches = query.collect_batches(batch_size=4096, spill=True,
                                memory_budget_bytes=8 * 1024 * 1024)
try:
    for batch in batches:
        print(batch)
finally:
    batches.close()
```

This explicit CPU path uses temporary SQLite files for joins, grouping and
sorting; install `openkl[cloud]` for PyArrow. It yields bounded output batches
and cleans up on completion, errors or iterator close. The budget checks batch
payloads and configures SQLite's cache; it is not a hard process-memory limit.
See the [execution guide](docs/execution.rst) for supported types and semantics.

## Performance

The file I/O benchmarks compare OpenKL, PyArrow and Polars at
[100,000 rows](benchmarks/results/file-io-macos-arm64-100k.json) and
[1 million rows](benchmarks/results/file-io-macos-arm64-1m.json) on Parquet reads,
filter and projection, CSV ingestion, and filtered Parquet writes. Each sample runs in a fresh
process and records elapsed time and peak RSS. The harness checks all output
values and row order after measurement. See the [file workflows guide](docs/file_workflows.rst)
for the reproduction command and examples of contracts, lineage and version comparison.

The comparison harness defaults to OpenKL's CPU backend so its results are
comparable with the CPU dataframe libraries. It constructs inputs once,
checks each backend's fully materialized result against pandas, warms each
implementation, then interleaves and rotates timed runs. Library thread
defaults are retained and reported as such; results therefore describe the
default configurations on the recorded machine, rather than a forced
single-thread comparison. Use `--openkl-device auto` only when you explicitly
want to measure OpenKL's automatic device selection.

Run a quick comparison with
`PYTHONPATH=python python benchmarks/bench_vs_libraries.py --rows 100000 --repeats 3 --output /tmp/openkl-bench.json`.
The JSON includes raw samples, input fingerprint, software versions, hardware,
device selection, and measurement policy. Use larger row counts to study
throughput scaling; input construction is excluded from timings.

Run the whole-workflow comparison with
`PYTHONPATH=python python benchmarks/bench_audited_pipeline.py --rows 100000`.
It checks pandas and OpenKL results for grouped totals, rejected order IDs,
and unmatched records, and writes runtime, peak process memory, and input
fingerprints to JSON.

### Current CPU comparison

The following seeded runs were recorded on an Apple arm64 host with macOS
27.2.1, 14 logical CPUs, Python 3.12.2, NumPy 2.0.2, pandas 3.0.6,
Polars 1.38.1 and DuckDB 1.5.6. OpenKL used `device="cpu"`; each library kept
its normal thread settings. Results were checked against pandas before
timing, and timed runs were interleaved. Times are medians in milliseconds;
lower is faster. The raw samples, versions, workload fingerprints and policy
are in the [1M-row](benchmarks/results/2026-11-25-macos-arm64-1m.json),
[5M-row](benchmarks/results/2026-11-25-macos-arm64-5m.json), and
[10M-row](benchmarks/results/2026-11-25-macos-arm64-10m.json) result files.

| Operation | Rows | OpenKL | pandas | Polars | DuckDB |
| --- | ---: | ---: | ---: | ---: | ---: |
| groupby-sum | 1M | 3.64 | 20.29 | 4.29 | 5.87 |
| sort | 1M | 13.46 | 79.94 | 10.45 | 12.79 |
| join | 1M × 100k | 4.59 | 17.02 | 2.82 | 14.38 |
| filter | 1M | 1.15 | 3.52 | 0.41 | 4.81 |
| read_csv | 1M | 11.10 | 76.08 | 3.48 | 75.80 |
| groupby-sum | 5M | 17.85 | 58.77 | 14.77 | 17.89 |
| sort | 5M | 93.98 | 545.13 | 57.95 | 142.52 |
| join | 5M × 100k | 20.04 | 58.52 | 12.55 | 138.89 |
| filter | 5M | 3.93 | 18.17 | 3.03 | 26.96 |
| read_csv | 5M | 46.85 | 358.45 | 15.51 | 330.08 |
| groupby-sum | 10M | 33.28 | 104.24 | 28.86 | 44.83 |
| sort | 10M | 194.90 | 1166.69 | 125.75 | 304.13 |
| join | 10M × 100k | 38.12 | 155.65 | 25.24 | 271.70 |
| filter | 10M | 7.42 | 36.79 | 5.98 | 52.63 |
| read_csv | 10M | 84.31 | 713.89 | 30.49 | 653.45 |

For the row-index API, a focused 5M-value benchmark measured OpenKL at
64.02 ms, pandas `Series.argsort` at 554.09 ms, NumPy stable `argsort` at
507.09 ms, and Polars `arg_sort` at 54.44 ms. Every implementation returned
the same row permutation. This measures `DataFrame.argsort` and index arrays,
separately from the full-table `sort_values` results above. Reproduce it with
`PYTHONPATH=python python benchmarks/bench_argsort.py --rows 5000000 --repeats 5 --seed 0 --output /tmp/openkl-argsort.json`;
raw samples and environment details are in the
[argsort result JSON](benchmarks/results/2026-11-25-macos-arm64-argsort-5m.json).

OpenKL was faster than pandas on these measured workloads. Polars was faster
on most of them, so these results support workload-specific comparisons and
do not establish that OpenKL is the fastest dataframe library. CPU CSV reading
at 5M rows fell from 52.58 ms to 46.85 ms after removing an intermediate
numeric-vector copy during ingestion; both timings used the same interleaved
harness and 3 repeats.

Reproduce the 10M-row run with:

```sh
PYTHONPATH=python python benchmarks/bench_vs_libraries.py --rows 10000000 --repeats 3 --seed 0 --openkl-device cpu --output /tmp/openkl-10m.json
```

### Whole-workflow and focused measurements

The audited 1M-row CSV-to-contract-to-filter-to-join-to-groupby workflow also
matched pandas outputs exactly. Its median runtime was 111 ms for OpenKL and
195 ms for pandas. Peak process RSS was 589 MB for OpenKL and 329 MB for
pandas, so the runtime win currently comes with higher memory use. The largest
remaining OpenKL stages were contract splitting (41 ms) and checked join
(32 ms). Run it with `PYTHONPATH=python python
benchmarks/bench_audited_pipeline.py --rows 1000000 --repeats 3 --output
audited.json` to record samples, stage timings, memory, and input hashes.

In a separate seeded 1M-row string equality benchmark, OpenKL took 2.5 ms for
scalar equality and 4.0 ms for Series-to-Series equality; pandas took 1.8 ms
for each. OpenKL remains slower on these comparisons. Native execution reduced
Series-to-Series equality from 196 ms for the former per-row Python loop.
Reproduce the run with `PYTHONPATH=python python
benchmarks/bench_string_compare.py --rows 1000000 --repeats 5 --output
string-compare.json`. These measurements show that performance depends on the
operation and workload; they are not a claim that OpenKL is universally faster.

Selected custom workflow operations were compared with result-equivalent pandas code and checked for equality before timing (`benchmarks/bench_custom_workflows.py`). Each cell shows the observed speed ratio for that workload:

| Rows | profile_data | parse_numeric | checked_merge | compare_rows |
| --- | ---: | ---: | ---: | ---: |
| 10,000 | 2.4× | 2.1× | 3.3× | 9.2× |
| 100,000 | 1.4× | 2.2× | 1.4× | 3.2× |
| 1,000,000 | 1.2× | 1.8× | 1.2× | 1.6× |

`okl.sql` runs supported single-table queries and selected inner joins and `HAVING` clauses natively. Other queries may fall back to SQLite. These measurements are in memory; see [limitations](#limitations) for larger-than-memory workloads.

## Devices

| Device | Hardware | Platform | Status in 0.1.0 |
| --- | --- | --- | --- |
| `cpu` | Host processor | macOS, Linux | Baseline. Always available and the fallback for every other device. |
| `metal` | Apple GPU | macOS | Selected native kernels. Float32 reductions and equal-length arithmetic pass conformance checks on an Apple M4 Pro. |
| `cuda` | NVIDIA GPU | Linux with the CUDA toolkit | Selected native kernels. Hardware qualification pending. |
| `hip` | AMD GPU | Linux, experimental | Selected native kernels. Hardware qualification pending. |
| `auto` | Best available | Current host | A preference: data already placed is not moved. |

A device name is a request, not a guarantee. Use the profiler to see where work actually ran:

```python
import numpy as np
import openkl as okl

a = okl.array(np.ones(16, dtype=np.float32), dtype="float32", device="cpu")
with okl.device("cpu"), okl.profile() as session:
    result = a + a
print(result.to_numpy())
print(session.events())
```

Swap `"cpu"` for `"metal"`, `"cuda"` or `"hip"` once the matching `is_*_available()` check returns `True`. Operations without a kernel on the requested device, such as Float64 min/max or reductions over columns with nulls, run on the CPU. The custom workflows always run on the CPU.

## Terminal workspace

Run `openkl` in an interactive terminal to open the workspace:


| Command | What it does |
| --- | --- |
| `/load "file.csv" name` | Load a CSV or Parquet file |
| `/save name "out.parquet"` | Write a dataset to CSV or Parquet |
| `/datasets`, `/inspect name`, `/drop name` | List, preview or remove datasets |
| `/sql SELECT …` | Run one SQL query |
| `/mode python`, `/mode sql` | Switch the input mode |
| `/device auto\|cpu\|metal\|cuda\|hip` | Choose the device for later operations |
| `/settings` | Device, mode, CPU threads, preview rows and profiling |
| `/vars`, `/history`, `/info`, `/help`, `/reset`, `/exit` | Variables, history, status, help, restart, quit |

Shortcuts: F2 settings, F3 switch Python/SQL, F4 datasets, F6 move between prompt and transcript, Ctrl+C stop a run, Ctrl+Q quit. Code runs in a local worker process that keeps variables between runs; it is not a sandbox.

Non-interactive commands for scripts:

```sh
openkl version                                     # version and build information
openkl info                                        # hardware and backend information
openkl doctor                                      # system diagnostics
openkl inspect data.csv                            # schema, row count and preview
openkl query data.csv "SELECT COUNT(*) FROM data"  # SQL on a file
openkl bench --rows 10000                          # quick reduction benchmark
```

## Features

| Area | What is included |
| --- | --- |
| Arrays | NumPy-compatible arrays with CPU, Metal, CUDA and HIP paths; LAPACK decompositions through Accelerate (macOS) or system LAPACK (Linux) |
| DataFrames | Columnar DataFrames with filtering, sorting, groupby, joins, reshaping, nulls, categoricals and decimals |
| SQL | `okl.sql` over DataFrames, `read_sql` / `to_sql`, native execution for common queries |
| I/O | Typed parallel CSV reader, Parquet, Arrow C Data Interface; Delta Lake and Iceberg via the `cloud` extra |
| Workflows | Thirty `df.custom` methods for profiling, validation, cleaning, events, comparisons and dataset splits, plus reusable pipelines, reports and monitoring |
| Larger-than-RAM CSV | `DiskDataset`: streamed, SQLite-backed queries with a bounded worker |
| Diagnostics | Outlier scores, event sessions and drift reports |
| Terminal | Interactive workspace and a scriptable CLI |

The repository also contains research modules (for example machine-learning, serving and vector-search code). They are not part of the qualified scope.

## Limitations

- **Data larger than RAM** can use `DiskDataset` or supported `LazyFrame.collect_batches` plans. `spill=True` adds CPU disk-backed joins, grouped aggregates and sorting through SQLite. Eager `collect`/`analyze` still materialize intermediates; batch payload limits do not cap process RSS.
- **SQL** supports a native subset of qualified inner joins and `HAVING`; unsupported query shapes and expressions use the in-memory SQLite fallback. This differs from the explicit lazy disk spill path.
- **GPU**: CUDA and HIP are not yet qualified on hardware, and unsupported operations fall back to the CPU.
- **Platforms**: native Windows is not supported; use WSL2.
- **API**: OpenKL is pre-1.0, so minor versions may change the API. It does not aim to reproduce all of pandas.

## Documentation

The [development inventory](docs/development_status.rst) distinguishes implemented
features from pending roadmap work. The [CPU correctness guide](docs/correctness.rst)
describes independent-reference tests, current semantics and verification limits.


Start with the [Getting Started guide](docs/getting_started.rst). The [execution guide](docs/execution.rst) covers reports, strict devices and disk batches; the [capability matrix](docs/CAPABILITIES.rst) lists execution paths. The [API stability and support policy](docs/API_STABILITY.rst) explains the alpha compatibility status and tested platform matrix. See [CHANGELOG.md](CHANGELOG.md) for release notes and [SECURITY.md](SECURITY.md) for security reporting. Examples and notebooks are available in [examples](examples/).

## Contributing

Contributions are welcome. Read [CONTRIBUTING.md](CONTRIBUTING.md) for build steps, tests and what a good pull request includes. Every change to arithmetic, nulls, sorting or joins needs a regression test against an independent reference such as pandas or NumPy.

```sh
python -m pip install -e ".[dev]"
python -m pytest tests/python tests/packaging -q
MYPYPATH=python python -m mypy --follow-imports=silent --disallow-any-expr tests/typing/core_api.py
```

Release history is in [CHANGELOG.md](CHANGELOG.md).

## Support and security

- **Questions and bugs:** [GitHub issues](https://github.com/Aqwel-AI/openkl/issues). Include the output of `openkl version`, your platform and a minimal reproducer.
- **Security vulnerabilities:** report them privately as described in [SECURITY.md](SECURITY.md). Please do not open a public issue.

## License

OpenKL is released under the [Apache License 2.0](LICENSE). Third-party notices are in [NOTICE](NOTICE).

Created by Aksel Aghajanyan at Aqwel AI.
