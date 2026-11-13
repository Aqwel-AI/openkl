Custom data workflows
=====================

OpenKL provides 30 custom workflows through ``df.custom``. They combine common
analysis steps with explicit policies and positional reports. No pandas,
Polars, SciPy, scikit-learn, or PyArrow import is required by these methods.
NumPy remains an existing OpenKL dependency.

.. code-block:: python

   import openkl as okl

   sales = okl.DataFrame({
       "customer": ["a", "a", "b"],
       "seconds": [0, 5, 20],
       "amount": [10, 12, 100],
   })
   profile = sales.custom.profile_data()
   failures = sales.custom.validate_rules({"positive": sales["amount"] > 0})
   cleaned = sales.custom.winsorize("amount", bounds={"amount": [0, 50]})
   print(cleaned["data"]["amount"].to_list())  # [10.0, 12.0, 50.0]
   print(cleaned["changes"])
   # [{'row': 2, 'column': 'amount', 'before': 100, 'after': 50.0}]

Runtime and return conventions
-------------------------------

* All methods execute eagerly on the CPU and materialize data in host memory.
  They are not streaming or accelerated GPU kernels. Existing native OpenKL
  execution capabilities do not imply acceleration for these workflows.
* Reports are Python dictionaries/lists. Row references are zero-based input
  positions, not index labels. Row-returning operations preserve input order
  and do not carry custom index labels into their new frames.
* Inputs are not modified. Cleaning returns ``data``, ``changes``, and
  ``parameters``. ``parse_numeric`` additionally returns ``failures``.
  Duplicate resolution reports removed/retained positions instead of cell edits.
* Split methods return lists of frames in ``data`` and corresponding NumPy
  int64 arrays in ``positions``. Hash sampling returns a single frame/array.
* Selected data columns must be supported scalars: numeric, boolean, or text
  (including categorical text). Vectors, nested data and decimal columns are
  unsupported. Operations returning whole frames check every copied column.
  Rebuilt native extensions preserve explicit null bitmaps and categorical
  metadata during row gathering. Older extensions use a compatibility path
  that rejects masked categoricals instead of silently changing their dtype.
  ``schema_diff`` is a metadata-only exception: it inspects native dtype
  descriptors without validating column values or vector dimensions.
* Missing means the native OpenKL null mask, including floating NaN. Infinities
  are not missing; methods requiring finite values reject them. Numeric fitting
  and distribution summaries exclude infinities where explicitly documented.
* Numeric transformations/statistics generally use float64. Integers above
  2**53 can lose precision in those calculations. Positional key comparisons,
  integer time ordering/bucketing and integer reconciliation sums retain integer
  precision when integer arguments are used. Use numeric times and choose one
  unit consistently; no implicit timezone or datetime-unit conversion is done.
* Invalid column names raise KeyError; unsupported input types raise TypeError;
  invalid thresholds, policies and ambiguous duplicate keys raise ValueError.
  Arithmetic exceeding float64 range can raise OverflowError.

1. Understand and validate data
-------------------------------

``profile_data(columns=None)``
   Per-column dtype, total/missing/distinct counts, missing rate and constant
   flag. Numeric columns also report finite minimum/maximum and nonfinite count.
   Empty-column missing rates are NaN. Use this before writing cleaning rules.

``validate_rules(rules)``
   A mapping of names to masks or callables receiving the frame. Boolean/0-1
   masks must have one element per row; false and null values fail. Return
   ``passed``, ``failures`` (row/rule/reason), and ``rules_checked``. Use for
   business requirements, such as positive amounts or valid date relationships.

``infer_contract(columns=None, max_categories=20)``
   Draft a contract with exact dtype strings, observed missing rates, finite
   numeric bounds, and allowed values for low-cardinality nonnumeric columns.
   Empty columns permit any missing rate. This is an editable draft, not a
   declaration that future data must have the same observed bounds.

``validate_contract(contract, allow_extra=True)``
   Check a mapping of column names to ``required``, ``dtype``,
   ``max_missing_rate``, ``min``, ``max`` or ``allowed`` rules. Unknown rules
   are rejected. Required defaults to true. Bounds require numeric columns.
   Return ``passed`` and ``failures``; column-level failures use ``row=None``.
   Use to check incoming datasets against reviewed requirements.

``missing_patterns(columns=None)``
   Group rows by the tuple of columns missing together. Return columns, count
   and rows for each pattern, including the no-missing pattern. Use to find
   coordinated ingestion failures rather than treating every column separately.

``duplicate_groups(keys=None, min_count=2)``
   Group equal keys and return key/count/rows for qualifying groups. Default
   keys are all columns; null keys compare equal. Use before deciding which
   duplicate record should survive.

2. Clean with a change report
------------------------------

``normalize_text(columns, form='NFKC', strip=True, collapse_whitespace=True, case=None)``
   Keyword-only options choose Unicode normalization, whitespace handling and
   lower/upper/casefold conversion. Missing values stay null; categorical output
   becomes text. Use to standardize identifiers or category labels deliberately.

``parse_numeric(columns, decimal='.', thousands=None, errors='coerce')``
   Parse text into float64 using explicit separators and strict three-digit
   thousands grouping. Accept outer whitespace and scientific notation. Currency
   symbols, invalid groups, NaN and infinity are rejected. ``coerce`` writes nulls
   and returns failures; ``raise`` aborts at the first failure. Separators and
   errors are keyword-only. Use for imported numeric text with known formatting.

``resolve_duplicates(keys, priority=None, ascending=False, ties='first')``
   Choose one row per key using optional priority columns, null priorities last,
   then first/last input-row ties. Ascending is a bool or one bool per priority
   column. Options after priority are keyword-only. Use to retain the newest or
   highest-priority record while recording which rows were removed.

``rare_categories(columns, min_count=2, min_fraction=0.0, replacement='__OTHER__', reference=None)``
   Fit counts on reference (default self), excluding nulls. Replace categories
   below either threshold; unseen values have count zero. Missing values stay
   null. Reject replacement-label collisions. Options are keyword-only. Use
   reference data to keep category policies independent of evaluation data.

``winsorize(columns, quantiles=(0.01,0.99), bounds=None, reference=None)``
   Cap finite numeric values using explicit bounds or reference quantiles.
   Nulls/infinities remain. ``bounds`` maps each selected column to a pair or
   None. Return learned bounds in parameters for reuse. All-invalid reference
   columns have no fitted bounds. Options are keyword-only. Use to limit extreme
   values with a documented, reproducible policy.

``fill_by_group(columns, by, method='median', fallback=None, reference=None)``
   Fill numeric nulls using finite group mean/median/min/max fitted on reference
   (default self). Unseen/all-invalid groups use fallback; None leaves them null.
   Existing infinities remain. Return fitted statistics in parameters. Options
   after by are keyword-only. Use when global imputation would ignore group
   differences. Group keys may be null and are then treated as one group.

3. Analyze events and intervals
-------------------------------

``session_summary(session, on, values=None)``
   Summarize counts, start/end/duration, original positions and optional finite
   numeric sums/means by session key. Keys and times must be finite/non-null.
   All-invalid aggregate groups have sum=0 and mean=None. Use after the existing
   ``df.sessionize`` method to measure session activity.

``event_gaps(on, by=None, name='event_gap')``
   Return a float64 Series aligned to input order. Sort chronologically within
   each group; ties follow input order. The first event per group is null.
   name is keyword-only. Use to measure inactivity or inter-event delays.

``funnel_report(event, on, steps, by, max_duration=None)``
   Follow ordered event subsequences per entity, choosing the first start and
   earliest later matching steps. Each event satisfies one step, even for
   repeated step names. Equal-time events follow input order. The optional
   inclusive deadline runs from the first step; failed attempts do not restart.
   Return step reach/conversion/mean transition durations plus positional entity
   traces. Initial conversion uses all entities. max_duration is keyword-only.
   Use to explain conversion paths and drop-off.

``cohort_retention(entity, on, period, origin=0, max_periods=12)``
   Acquisition is the first observed activity bucket. Buckets are
   floor((time-origin)/period); period must be positive. Count each entity once
   per bucket. Return cohort/period/cohort_size/active/retention records through
   the latest observed bucket, limited to max_periods offsets starting at zero.
   origin/max_periods are keyword-only. Use for fixed-duration retention;
   first-observed acquisition and incomplete final buckets affect interpretation.

``interval_join(right, left_on=('start','end'), right_on=None, by=None, closed='left', how='inner', max_pairs=100000)``
   Return left/right row positions and overlap start/end/duration. Right column
   names default to left_on. ``left`` uses [start,end), excluding zero-length
   matches; ``both`` also matches endpoint contact. A left join reports unmatched
   rows with right_row=None. Optional by keys have the same names on both sides.
   Options after right_on are keyword-only. max_pairs bounds output size;
   this CPU candidate scan can still require quadratic work. Use for overlapping
   appointments, validity periods, or resource allocations.

``interval_coverage(start, end, by=None, window=None)``
   Sweep half-open intervals to return union duration, duration with at least
   two active intervals, uncovered gaps and coverage rate. Optionally clip to
   a window; otherwise use observed group extents. Zero-length extent rates are
   None. by/window are keyword-only. Use for uptime or scheduling coverage without
   double-counting overlapping intervals.

4. Explain dataset changes
--------------------------

``categorical_drift(reference, columns, include_missing=True)``
   Return total variation distance, frequency tables, and new/disappeared
   categories. Nulls are a category by default. Distance is None when either
   included sample is empty; no automatic drift threshold is applied.
   include_missing is keyword-only. Use alongside existing numeric drift_report.

``missingness_drift(reference, columns=None)``
   Return missing counts/rates and current-minus-reference rate differences.
   Infinities are not missing. Empty-input rates/differences are None. Use to
   spot ingestion or source-completeness regressions.

``schema_diff(reference)``
   Return added/removed columns, exact dtype changes, and reordering of shared
   columns. This checks native dtype descriptors, not value-level rules or
   vector dimensions. Use before comparing records from successive deliveries.

``compare_rows(reference, keys, columns=None, rtol=0.0, atol=0.0)``
   Require unique finite/non-null keys on both sides. Return inserted/deleted
   positions, changed cells, and unchanged row count. Compare shared non-key
   columns by default; use schema_diff for unshared columns. Tolerances are
   keyword-only and reference-relative:
   abs(current-reference) <= atol+rtol*abs(reference). Use to explain record edits.

``reconcile_totals(reference, by, columns, rtol=0.0, atol=0.0)``
   Compare grouped finite sums, with valid counts and reference-relative
   tolerances. All-invalid groups sum to zero; absent groups have total=None
   and fail. Integer sums use Python integers. Tolerances are keyword-only.
   Use for comparing exports, source systems, or accounting aggregates.

``change_points(column, threshold, drift=0.0, min_segment=3)``
   Two-sided CUSUM in input row order. Fit the first min_segment values as the
   baseline; accumulate deviations with a drift allowance. Alarm at threshold,
   reset and refit on the latest min_segment values. Alarms are at least
   min_segment rows apart. Return alarm row/direction/score/baseline. drift and
   min_segment are keyword-only. Use for exploratory shifts, not a significance
   test or an estimate of the exact underlying change location.

5. Prepare and check ML datasets
--------------------------------

``leakage_report(other, entity=None, on=None, row_columns=None, max_examples=20)``
   Return shared-entity counts, distinct identical-row overlap, and overlapping
   observed time ranges, with capped examples. By default duplicate detection
   uses all shared columns and nulls compare equal. Entity keys/times must be
   finite/non-null. Options are keyword-only. These are warnings to investigate,
   not proof of leakage or a guarantee that unflagged data is safe.

``group_split(by, fractions=(0.7,0.2,0.1), seed=0)``
   Assign each key to one partition using a tagged SHA-256 hash. Equal keys stay
   together; row ordering does not affect membership. Fractions must sum to one;
   achieved group/row proportions are approximate. Keys must be finite/non-null.
   seed is keyword-only. Use to keep customers, patients, or devices within one
   partition. The method does not stratify class labels.

``time_split(on, cutoffs)``
   Split finite numeric times at strictly increasing cutoffs. Cutoff-equal events
   enter the later partition. Use for chronological train/validation/test data.
   Input order is preserved within each partition, rather than sorted implicitly.

``purged_time_split(on, label_end, cutoffs, embargo=0)``
   Treat label intervals as closed [on,label_end]. Remove rows whose labels
   reach/cross their partition's next cutoff; remove later events in
   [cutoff,cutoff+embargo). Return excluded positions and reasons. label_end must
   be finite and >= on. embargo is keyword-only and uses the same time units.
   Use when labels describe future windows that could overlap split boundaries.

``sample_by_hash(keys, fraction=0.1, seed=0)``
   Select keys with hash fraction below the requested fraction. Stable across
   process restarts and row ordering; repeated keys share membership. Fractions
   are probabilities, not exact quotas. seed is keyword-only. Use for repeatable
   subsets as new data arrives. Hashes distinguish numeric and text types;
   changing key types can change membership. Negative and positive zero match.

``feature_health(columns=None, missing_threshold=0.5, correlation_threshold=0.98, identifier_threshold=0.98, identifier_min_count=20, min_pair_count=3)``
   Return constant/mostly-missing/near-identifier flags and correlated numeric
   pairs. Identifier ratio is distinct/non-null count with a minimum sample
   count. Pearson correlations use pairwise finite values and skip constant
   pairs. Options are keyword-only. Use as a review checklist; do not remove
   features automatically from this report. Pair comparisons cost O(columns^2
   * rows), so select the relevant columns.

Why choose these OpenKL workflows?
----------------------------------

Choose them when a supported workflow fits your task and you want:

* One interface for contracts, cleaning audits, event analysis, reconciliation
  and reproducible dataset membership.
* An explanation of failed rules, changed cells, removed duplicates or purged
  rows alongside the result, without writing a separate reporting layer.
* Direct use of existing OpenKL frames without converting them to pandas or
  requiring additional analytics packages for these 30 operations.
* Explicit reference datasets, thresholds, time boundaries and tie policies.

The advantage is the packaged workflow and report format. These algorithms are
not exclusive to OpenKL; they can also be implemented using other libraries.
No speed, lower-memory, GPU, or universal replacement claim is made here.

pandas remains a reasonable choice when its broader indexing, IO, time-series
and general data-manipulation APIs fit your task; its
`official user guide <https://pandas.pydata.org/docs/user_guide/index.html>`_
documents those capabilities. pandas describes itself as an in-memory analytics
tool in its `scaling guide <https://pandas.pydata.org/docs/user_guide/scale.html>`_.
These new OpenKL workflows also materialize data in memory, so they do not
establish an advantage for datasets larger than RAM. For large SQL/lazy-query
workloads, compare suitable engines on the actual workload before choosing.

Examples and lightweight checks
-------------------------------

``examples/11_custom_data_workflows.py`` calls every method with small inputs.
The test suites check hand-calculated results, argument errors, empty datasets,
null preservation, integer precision, split boundaries, deterministic membership,
and operations while imports of optional data libraries are blocked.

.. code-block:: sh

   PYTHONPATH=python python examples/11_custom_data_workflows.py
   PYTHONPATH=python python -m pytest tests/python/test_custom_*.py \
       tests/python/test_data_diagnostics.py tests/python/test_nulls.py -q

These are functional checks. They do not qualify performance, GPU backends,
installed-wheel compatibility, or every Python/platform combination.

For fitted cleaning, exported reports, checked relationships/joins, workflow
history, batch diagnostics, monitoring and uncertainty estimates, see
``docs/reusable_workflows.rst``. Measured local CPU results are documented in
``docs/workflow_benchmarks.rst``.
