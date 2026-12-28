File workflows
==============

Install the ``cloud`` extra for PyArrow-backed CSV and Parquet workflows.

Validation, version comparison and audit
----------------------------------------

.. code-block:: python

   from openkl import files

   contract = {
       "order_id": {"dtype": "int64", "not_null": True, "unique": True},
       "amount": {"dtype": "double", "min": 0, "max": 10000},
       "note": {"required": False, "dtype": "string"},
   }
   validation = files.validate_contract("sales.parquet", contract=contract)
   diff = files.compare_versions("previous.parquet", "sales.parquet", keys="order_id")
   files.audit_report("sales.parquet", "audit.html", keys="order_id",
                      previous="previous.parquet", rules={"amount": {"min": 0}})

Contract columns are required by default. Type names are Arrow schema strings.
The contract is a plain dictionary and can be saved as JSON when its values are
JSON-compatible. Add ``not_null`` to count nulls as violations of a column rule.

Version comparison reports column additions, removals, type and nullability
changes, relative order, row changes and null-count deltas. The row comparison
uses fields compatible in both files and requires unique, non-null keys.
For explicit reconciliation use ``files.reconcile_schema`` with
``columns_policy="union"`` or ``"exact"`` and ``type_policy="safe"`` or
``"exact"``. Union fills absent columns with nulls. Safe mode uses Arrow
promotion and checked casts. HTML audit examples can include source values.
Set ``max_examples=0`` to omit those examples.

Contract evolution and impact previews
-------------------------------------

Compare two DataFrame contract versions without reading cell values:

.. code-block:: python

   comparison = frame.custom.compare_contracts(before_contract, after_contract)
   print(comparison["backward_compatible"])
   comparison.to_html("contract-comparison.html")

Preview their impact against the same, unchanged frame:

.. code-block:: python

   preview = frame.custom.preview_contract_change(before_contract, after_contract)
   print(preview["newly_rejected_positions"])
   print(preview["newly_accepted_positions"])
   preview.to_html("contract-preview.html")
   preview.to_json("contract-preview.json")

These methods use the DataFrame ``validate_contract`` rule vocabulary:
``required``, exact-string ``dtype``, ``max_missing_rate``, numeric ``min`` and
``max``, and ``allowed``. They do not compare Arrow file-contract definitions,
which have a different vocabulary. Evolution supports scalar string, boolean
and numeric allowed values. Allowed-value ordering and duplicates do not affect
compatibility. Null members do not constrain missing values: nulls are always
skipped by the allowed-value check, and missing-rate rules control them.
Numeric bounds retain integer precision.

A potentially breaking change can reject previously accepted inputs. Examples
include making a column required, tightening bounds or missing-rate limits,
removing allowed categories, adding constraints to previously unconstrained
columns and rejecting extra columns. Changing an exact dtype is potentially
breaking even if its numeric range widens; validation does not implicitly cast.
Removing a contract column relaxes acceptance when extras are allowed, but
makes that column an illegal extra when extras are rejected. Adding an optional
column with constraints can reject previously accepted data if that column was
previously permitted as an unconstrained extra.

The default extra-column policies are both ``True``. If a saved contract uses a
strict policy, supply ``before_allow_extra=False`` and/or
``after_allow_extra=False`` explicitly to either method. Definitions do not
encode those options. Validation-acceptance compatibility is distinct from
downstream schema compatibility: removing a rule never drops a DataFrame column.
Classifications are conservative because interacting constraints can make a
flagged restriction redundant. Passing the current-data preview does not prove
future-data compatibility.

Preview reports include before/after accepted and rejected row counts,
``batch_failed`` flags, positional failures and ``rule_impacts``. Rule-impact
counts cover distinct affected rows per column/rule and can overlap. A missing
required column, dtype mismatch, extra-column violation or excessive missing
rate is batch-level and rejects every row, matching ``split_contract``. Empty
batches can still have a batch failure despite zero rejected positions.
Invalid definitions and unsupported validation operations raise errors.

Previews validate eagerly twice and do not construct accepted/rejected frame
copies. They export no source cell values, but rule definitions and allowed
categories remain visible. HTML caps changes, failure examples and row-position
examples with ``max_examples=100`` per section; JSON retains full evidence.
Notebook displays and exports work offline without JavaScript. Selecting fields
with ``to_html(fields=[...])`` retains the generic metadata export.

Run ``PYTHONPATH=python python examples/18_contract_evolution.py --output
/tmp/contract-evolution`` for a dashboard showing tightening, relaxation and a
new required column, with independent pandas acceptance-mask checks.

Streaming and incremental conversion
------------------------------------

``rename_columns``, ``cast_columns``, ``mask_columns``, ``normalize``,
``reconcile_schema`` and ``deduplicate`` read and write batches. Set
``batch_size`` to control the number of rows per batch. Exact deduplication
retains one key per distinct row key. Global sorts, joins, row comparisons and
file audit statistics can still materialize data.

``files.convert_changed(paths, output_dir)`` reuses completed conversions
for matching SHA-256 fingerprints. It reads every current input to hash it
and converts only new content. Use a dedicated cache directory and consume
the returned paths. Removed inputs are absent from the returned mapping.
Prior outputs remain in the cache.

Mutable partition rollups
-------------------------

``PartitionRollup`` caches per-partition grouped sums and non-null counts for
local Parquet files. Group keys must be non-null strings, booleans or integers;
values must be integers or finite floats (null values are excluded from counts).
Selected key/value column types must agree across partitions and refreshes.
Other columns are not part of the rollup schema.

.. code-block:: python

   import openkl as okl

   rollup = okl.PartitionRollup(by="region", value="amount", allow_updates=True)
   report = rollup.refresh(["january.parquet", "february.parquet"])
   rollup.save("rollup.json")

   # January was replaced; February is unchanged; March is new.
   rollup = okl.PartitionRollup.load("rollup.json")
   report = rollup.refresh(["january.parquet", "february.parquet", "march.parquet"])
   report.to_html("refresh.html")
   report.to_json("refresh.json")

Every refresh takes the **complete current file list**. Omit a removed partition
from that list; a nonexistent path included in the list is an error. Duplicate
paths are deduplicated. An empty list clears the cached dataset when updates
are enabled. When all files are removed, the schema is reset for a subsequent
fresh dataset. The default ``allow_updates=False`` preserves append-only checks
and rejects replacements/removals. ``load(path, allow_updates=True)`` can opt an
existing checkpoint into reconciliation.

Change detection compares local device/inode, size, modification time and change
time. It does not hash file contents or provide filesystem snapshot isolation;
keep inputs stable during refresh. All current files are checked again after
reads. Failed reads, schema changes, invalid values or detected concurrent
changes leave prior in-memory state intact. Retry after stabilizing the inputs.
Checkpoint saving atomically replaces the destination after writing and flushing
a temporary file; a failed replacement preserves the previous checkpoint.

Only added and changed partition data is read. Removals recombine cached
aggregates without reading remaining file data. Group totals are recombined
rather than updated by subtracting old floating-point totals. Integer sums stay
exact; floating-point grouping can round differently from a full row-by-row
recomputation. The cache scales with groups per partition and is not a bounded
memory streaming engine.

Reports retain ``groups``, ``added_files`` and ``partition_count`` and add
``updated_files``, ``removed_files``, ``read_files``, ``reused_files``,
``changed_groups`` and ``checkpoint_migrated``. Each changed group records its
before/after sum and count; ``None`` denotes a group that is absent. All-null
groups still have sum zero and count zero. The HTML view caps examples per
section with ``max_examples=100``; JSON retains full evidence. Pass
``show_paths=False`` to omit partition paths from HTML. Group values remain
visible. Exports work offline without JavaScript.

Version 2 checkpoints validate cached partition totals against combined totals
and preserve the update policy. Version 1 checkpoints remain readable; their
first successful refresh rereads current files once to populate the partition
cache. Save after that refresh to write version 2. An update-enabled legacy
checkpoint must be refreshed before it can be saved with the new policy.

Run ``PYTHONPATH=python python examples/17_incremental_partition_refresh.py
--output /tmp/partition-refresh`` for an addition/replacement/removal walkthrough
with a checkpoint restart, independently checked against pandas.

Recipes and lineage
-------------------

Use ``DatasetManifest.capture`` to fingerprint named local inputs and
``DatasetRecipe.save`` to save steps. A recipe can run a ``clean`` step
containing an existing ``CleaningPipeline`` step list and a ``validate`` step
containing a DataFrame contract. ``DatasetRecipe.run_to_file(root, output)``
publishes a new CSV or Parquet file and reports the output fingerprint,
the input fingerprints, transformations and step row counts. Use
``report.to_json("lineage.json")`` to keep this metadata. Use
``frame.custom.trace_grouped_sum(...)`` for row-level evidence through a
filter, checked join and grouped sum.

Explain averages and rates
--------------------------

``trace_grouped_metric`` extends grouped-sum tracing to ``aggregation="mean"``
and ``aggregation="rate"``. Both use an explicit predicate and an inner
many-to-one checked join, unique non-null source keys and non-null group keys.
Join key dtypes must match. Rates require matched, non-null numeric values of
0 or 1 and return fractions. Means and rates skip null values.

.. code-block:: python

   def trace(orders, customers):
       return orders.custom.trace_grouped_metric(
           customers, row_key="order_id", right_key="customer_id",
           on="customer_id", by="region", value="converted",
           predicate=lambda frame: frame["eligible"] == 1,
           aggregation="rate")

   before = trace(old_orders, old_customers)
   after = trace(new_orders, new_customers)
   comparison = new_orders.custom.compare_traces(before, after)
   comparison.to_html("conversion-changes.html")
   comparison.to_json("conversion-changes.json")

The trace output column is ``<value>_<aggregation>``. Existing
``trace_grouped_sum`` calls retain their output names and exact integer sums.
The ``source_rows`` records keep raw values. Mean/rate traces additionally
include ``group_counts``, counting matched non-null values in each group.

For each source row, comparisons retain ``before`` and ``after`` raw records
and an ``allocations`` list containing group, before allocation, after
allocation and delta. An allocation is the raw value divided by that group's
non-null count in that snapshot. An absent/excluded row contributes zero to a
defined group. A missing or all-null group has an undefined metric and
comparison delta (``None``), rather than an assumed zero baseline.

An unchanged row can have a changed allocation when the denominator changes;
these rows carry ``denominator_only=True``. Allocation deltas reconcile to each
defined group's metric delta subject to floating-point rounding. This is an
arithmetic decomposition; it does not identify a causal intervention. A rate
delta of 0.01 represents one percentage point. Groups with unchanged metrics
can still have changed source evidence.

The responsive HTML explorer includes ranked change bars, summary cards,
non-null counts, transition filters, search and keyboard-accessible evidence.
Selecting a chart group clears the current search/filter and opens its evidence.
The source-example limit applies per group and transition; aggregate counts and
subtotals still cover every changed row. ``show_keys=False`` hides source and
joined-row keys, and ``show_values=False`` hides raw values and row allocations.
Group labels and aggregate metrics remain visible. Exports embed no external
scripts, fonts or other network resources. The chart navigation and search need
JavaScript; evidence can still be expanded without it.

Run ``PYTHONPATH=python python examples/16_metric_change_explorer.py --output
/tmp/metric-explorer`` for a three-metric dashboard independently checked
against pandas, including allocation reconciliation for defined metrics.

Remote scans and diagnostics
----------------------------

``files.read``, ``read_batches``, ``search_rows``, ``preview`` and
``infer_schema`` accept remote paths supported by PyArrow, such as
``s3://bucket/sales.parquet``. Supply ``filesystem=`` with a path relative
to that filesystem for custom configuration. Supply ``format="parquet"`` or
``format="csv"`` when the remote path has no recognized extension.

``files.scan_diagnostics`` executes a CPU scan with the same projection and
filter arguments. It reports elapsed time, returned rows and batches, decoded
output bytes and the process peak RSS where available. Peak RSS includes
memory used by earlier work in the process. For Parquet row-group pruning
estimates, use ``files.explain_scan``.

Benchmarking
------------

Install PyArrow and Polars alongside OpenKL, then run:

.. code-block:: sh

   PYTHONPATH=python python benchmarks/bench_file_reads.py --rows 100000 --repeats 3 --output /tmp/openkl-file-io.json

The harness measures two-file Parquet reads, filtered and projected Parquet
reads, CSV ingestion and filtered Parquet writes. It records runtime and peak
process RSS for each sample and checks output values and order afterward.
