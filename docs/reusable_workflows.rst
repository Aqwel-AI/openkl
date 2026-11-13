Reusable and audited data workflows
===================================

These additions extend the 30 methods in ``docs/custom_workflows.rst``. They use
OpenKL, NumPy and Python's standard library, with no optional analytics package
requirement. CPU functional tests use the rebuilt native extension. Native
changes require rebuilding; copying only Python sources onto an older installed
extension does not install those fixes.

Fit cleaning once
------------------

``okl.CleaningPipeline(steps)`` accepts an explicit, nonempty list of operation
dictionaries. Supported operations are normalize_text, parse_numeric,
rare_categories, fill_by_group and winsorize. Each needs explicit columns;
fill_by_group also needs by. Reference arguments and arbitrary callables are
not accepted in pipeline configuration.

.. code-block:: python

   import numpy as np
   import openkl as okl

   train = okl.DataFrame({"group": ["a", "a"], "amount": np.array([10., 20.])})
   future = okl.DataFrame({"group": ["a"], "amount": np.array([np.nan])})
   pipeline = train.custom.pipeline([
       {"operation": "fill_by_group", "columns": "amount", "by": "group"},
       {"operation": "winsorize", "columns": "amount", "quantiles": [0, 1]},
   ])
   cleaned = pipeline.transform(future)
   assert cleaned["data"]["amount"].to_list() == [15.0]

``fit(frame)`` returns self and fits later steps on earlier steps' results.
``transform(frame)`` reuses saved counts, group statistics and numeric bounds;
it does not fit against future data. ``fit_transform(frame)`` combines these
operations. All fitted input columns must exist with matching dtype strings;
additional columns are permitted. Failed fits retain the previous fitted state.

Transform returns a WorkflowReport containing data, per-step reports, cell
changes and input/output schemas. ``explain()`` describes planned/fitted steps
and materialization. This is an eager pipeline: each step currently copies the
full frame. It is not integrated into native lazy-plan optimization or fusion.

``save(path)`` / ``CleaningPipeline.load(path)`` and ``to_json()`` /
``CleaningPipeline.from_json(text)`` persist versioned JSON, including fitted
state and a checksum for accidental-corruption detection. No pickle or saved
callable code is executed. The checksum is not authentication of an artifact.

Separating fitting from transformation supports consistent preprocessing and
avoids learning preprocessing statistics from evaluation data; see
`scikit-learn's preprocessing guidance <https://scikit-learn.org/stable/common_pitfalls.html>`_.

Standard reports
-----------------

``okl.WorkflowReport(result, name='workflow')`` is a read-only mapping interface
over a result dictionary. Existing workflows keep their dictionary return types;
``df.custom.report(result, name=...)`` wraps them explicitly. Nested values and
data frames are ordinary objects, not deeply immutable copies.

* ``summary()`` returns available status/count fields and data descriptors.
* ``to_json(path=None)`` returns strict JSON, optionally writing UTF-8 text.
* ``WorkflowReport.from_json(text)`` loads a report artifact.
* ``to_html(path=None)`` returns a standalone HTML page with escaped user text,
  optionally writing it. The report is text, with no external scripts or assets.

Frame/Series values are exported as schema/row-count descriptors, never their
cell buffers. Arrays, position lists, audit entries and other report values are
exported, so large reports can still produce large files. Loading reports does
not reconstruct data frames. Tagged encodings preserve tuples and nonfinite
scalars; duplicate JSON keys and nonstandard NaN/Infinity tokens are rejected.
These exports are report artifacts, not a dataset serialization format.

Relationship requirements and joins
-----------------------------------

``df.custom.validate_unique(keys, allow_null=False)``
   Check compound keys and report every member of each duplicate group. Null
   keys fail by default; with allow_null=True, equal null keys are grouped.
   Nonfinite numeric keys always fail. Return passed/failures/duplicates.

``df.custom.validate_foreign_keys(parent, keys, parent_keys=None, allow_null=True, require_unique_parent=True)``
   Report orphan child rows. Parent keys default to the same column names.
   Any-null child keys are exempt when allowed; nonfinite keys fail. Parent
   keys must be finite/non-null and, by default, unique. An ambiguous parent
   reference raises ValueError. Options after parent_keys are keyword-only.

``df.custom.validate_required_when(columns, condition, name='required_when')``
   Require values where a bool/0-1 mask or callable(frame) is true. Null condition
   entries fail explicitly. Report missing cells by input position. name is
   keyword-only. For example, require a shipment identifier for shipped orders.

``df.custom.checked_merge(right, on, how='inner', validate='many_to_one', suffixes=('_x','_y'), max_rows=1000000)``
   Join one or multiple identically named key columns. Validate one_to_one,
   one_to_many, many_to_one or many_to_many cardinality before materializing.
   Calculate the exact output row count and reject expansion beyond max_rows.
   how supports inner/left/right/outer; all options after on are keyword-only.
   Null/nonfinite keys and key dtype mismatches are rejected. Suffix collisions
   raise ValueError. Compound keys and coalesced outer keys retain integer
   precision. Missing payloads have real null masks, including integer/text data.
   The result report includes data, unmatched input positions and left/right
   output positions (-1 for an absent side). Traverse left input order, then
   unmatched right rows. This is a CPU Python hash join with native column
   gathering, not a claim about the existing optimized native merge engine.

Workflow history and inspection
--------------------------------

``history = df.custom.history()`` or ``okl.WorkflowHistory(df)`` starts an
explicit execution history. ``history.run(operation, **arguments)`` runs a
custom operation and returns its normal result. A single returned data frame
advances ``history.frame``; split lists and report-only results leave it unchanged.
Factory methods are excluded. Failed operations are recorded before their
original exception is re-raised.

Records contain operation/arguments, input/output schemas and row counts,
available result counts, fitted parameters, status and elapsed wall-clock time.
Frame/Series arguments are represented by metadata; callables by descriptive
names. ``explain()`` returns a detached history. ``report()`` returns an exportable
WorkflowReport. Callable code and reference datasets are not captured for replay.
History describes executions, rather than pretending to be a deferred query plan.

Exact diagnostics in batches
-----------------------------

``DiskDataset.custom.profile(sql, schema, parameters=(), batch_size=4096)`` and
``DiskDataset.custom.validate_contract(sql, schema, contract, parameters=(), batch_size=4096, allow_extra=True, max_failures=100)``
reuse the existing read-only query worker and query_batches context. The
ordered result schema maps each query output position to int64/float64/string;
query result width must match. It is caller-supplied, not inferred from aliases.
Options after parameters are keyword-only.

Both return exact row and missing counts, numeric finite/nonfinite counts,
min/max, sums and means, plus dynamic SQLite value/type mismatches. Empty numeric
columns have sum=0 and mean=None. Distinct counts are intentionally absent.
Integer totals use Python integers; floating totals can raise OverflowError.

Contract rules match the existing required/dtype/missing-rate/bounds/allowed
rules. Dtype checks use declared result types. Missing-rate limits apply to the
whole query, not individual batches. Failure totals and per-rule counts are
exact, while stored examples are capped at max_failures. A row can fail several
rules and contribute several failures. In-memory wrapper state grows with the
schema, existing batch and capped examples, not the number of distinct values.
SQLite may still allocate query memory: there is no hard process-memory promise.

Persisted baseline monitoring
------------------------------

``monitor = df.custom.fit_monitor(columns=None, bins=10, include_missing=True)``
or ``okl.BaselineMonitor.fit(...)`` stores summaries of selected columns, not raw
rows. Numeric baselines use up to bins quantile-based bins (1..1024), excluding
nulls/infinities. Constant baselines use less/equal/greater buckets. Categorical
baselines store exact category counts, with nulls included by default. Category
state can grow with cardinality; this is not a fixed-memory sketch.

``monitor.compare(current, thresholds=None)`` returns metrics, schema changes,
warnings and threshold failures. Numeric drift is histogram total variation,
not the existing exact empirical KS metric. Categorical drift is total variation
over categories. Binning can hide shifts within a bin; choose bins deliberately.
Missing rates count native nulls/NaNs, not infinity. Thresholds are explicit:

.. code-block:: python

   monitor = train.custom.fit_monitor("amount", bins=4)
   monitored = monitor.compare(future, {
       "amount": {"drift": 0.2, "missing_rate_increase": 0.1},
   })

Available limits are drift, missing_rate and missing_rate_increase, each in
[0,1]. Schema mismatches fail; unmonitored extra columns are permitted. A requested
metric that cannot be calculated fails as insufficient_data. Without a threshold,
undefined distributions produce a warning without an invented drift decision.
``describe()``, ``to_json()/from_json()`` and ``save()/load()`` expose/persist
versioned, checksummed summaries.

Uncertainty estimates
-----------------------

``df.custom.proportion_interval(column, confidence=0.95)``
   Wilson score interval for numeric 0/1 or boolean outcomes. Exclude nulls;
   reject other values or an empty effective sample. Return estimate, interval,
   count/successes, confidence and method. Requires independent Bernoulli
   observations; see `NIST's Wilson formula <https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm>`_.

``df.custom.mean_interval(column, confidence=0.95, resamples=500, seed=0, max_draws=10000000, batch_size=64)``
   Seeded percentile-bootstrap mean interval. Exclude nulls/infinities, require
   a nonempty sample, and bound resamples*effective_sample_size by max_draws
   before allocating. Resampling chunks are capped at one million draws.

``df.custom.mean_difference_interval(other, column, other_column=None, paired=False, confidence=0.95, resamples=500, seed=0, max_draws=10000000, batch_size=64)``
   Current-minus-other mean interval. Independent mode resamples each group
   separately. Paired mode requires equal row counts, excludes invalid pairs
   together, and resamples aligned differences. This is positional pairing,
   not an implicit join by entity. All options after other_column are keyword-only.

Confidence must be strictly between zero and one; bootstrap resamples >=2.
Options after column are keyword-only for proportion/mean intervals. Bootstrap
calculations use float64 and assume IID observations or IID pairs; serially
dependent events need another method. Small/constant samples may yield degenerate
intervals. Percentile intervals have no guaranteed finite-sample coverage and do
not implement BCa correction. SciPy documents the distinction between
`percentile/basic/BCa bootstrap methods <https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html>`_.

Native correctness changes
---------------------------

The native take path now propagates explicit validity masks and marks missing
join/gather indices null. It gathers supported fixed-width types, preserves
categorical dictionaries/order and decimal/vector metadata, and shares those
guarantees with bitmap/metadata-sensitive filtering. Mask application preserves
categorical and vector metadata. Float16 NaN is recognized as missing.
CPU regression tests exercise actual rebuilt native operations. GPU behavior
has not been qualified by these changes.

Examples and verification
--------------------------

``examples/12_reusable_audited_workflows.py`` demonstrates all eight groups. Run
with --output DIRECTORY to retain artifacts, or omit it to use temporary files.

.. code-block:: sh

   PYTHONPATH=python python examples/12_reusable_audited_workflows.py
   PYTHONPATH=python python -m pytest tests/python/test_custom_*.py \
       tests/python/test_workflow_*.py tests/python/test_data_diagnostics.py \
       tests/python/test_nulls.py tests/python/test_join.py -q

The plan is in ``docs/workflow_expansion_plan.rst``. The reproducible benchmark
runner is ``benchmarks/bench_custom_workflows.py``; full measurements and
comparison limitations are in ``docs/workflow_benchmarks.rst``.
