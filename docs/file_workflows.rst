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
