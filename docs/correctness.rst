CPU correctness and conformance checks
=====================================

The correctness suite compares OpenKL with independent references, rather than
using OpenKL output to construct expected answers. It covers typed numeric
boundaries, nullable data, empty inputs, duplicate keys, Unicode and embedded
NUL characters. Generated tests use reproducible Hypothesis settings and shrink
failures to small counterexamples. Fixed regressions remain in the suite.

Run the targeted Python checks after rebuilding the extension:

.. code-block:: sh

   cmake --build build --target _openkl openkl_arrow_import_tests --parallel 4
   PYTHONPATH=python python -m pytest tests/python/test_dataframe_conformance.py tests/python/test_arrow_import_conformance.py -q
   ctest --test-dir build -L correctness --output-on-failure

``test_differential.py``, ``test_fast_paths.py``, ``test_edge_cases.py``,
``test_c_data.py`` and the existing null, join, ingestion and execution tests
provide additional coverage. CI also runs the native correctness target with
the sanitizer build. A local ordinary test run is not sanitizer qualification.

Comparison policies
-------------------

* Explicit int64 keys and values are compared exactly, including values beyond
  float64's exact integer range. Nullable reference columns retain Arrow dtypes;
  reference construction never converts those keys through float buffers.
* Stable sorting compares row permutations, ascending/descending directions,
  multiple keys, nulls last, signed zero and both comparison/radix paths.
* Eager single-key joins compare row multisets for inner/left/right/outer joins,
  and pandas row order for inner/left. Null keys match null keys, but never zero
  or empty strings. Right/outer joins coalesce same-named, same-dtype keys.
* Eager merge accepts one key name or a one-name sequence. General composite
  eager joins are not implemented and raise an explicit error. Non-null
  compound keys are supported by ``custom.checked_merge``; supported lazy
  composite spill joins use ``collect_batches(spill=True)``.
* OpenKL grouped aggregation retains null-key groups. The independent pandas
  reference uses ``dropna=False`` explicitly. This differs from pandas' default
  key policy. Null aggregate values are skipped; all-null sums/counts are zero,
  while all-null integer minima/maxima retain null validity.
* Integer grouped sum/min/max outputs use int64 storage. Sums use a wider
  accumulator and raise ``OverflowError`` when the final result exceeds int64;
  representable results survive intermediate cancellation. This does not define
  overflow behavior for every other arithmetic API.
* Nullable comparisons preserve validity. Filtering excludes unknown predicate
  values. Boolean combinations implement three-valued AND/OR/XOR semantics for
  boolean masks. Large integer scalar comparisons avoid conversion through a
  double-valued scalar API; the uncommon exact path may allocate an operand
  buffer. Fractional and nonfinite thresholds on integer data are checked too.
* Inspection/collection of a lazy branch must not mutate a shared source plan.
* Slices preserve validity and scalar schema, including empty selections and
  decimal precision/scale. Native table concatenation preserves validity and
  checks schemas of its nonempty inputs.

Arrow import coverage
---------------------

The C Data importer copies supported buffers into OpenKL-owned storage. It
honors array offsets for values, bit-packed booleans, validity, strings,
string views, dictionary indices, decimals and timestamps. Narrow signed
integers widen to int32; uint16/uint32 widen to int64. uint64 values exceeding
int64 are rejected. Timestamp conversion to nanoseconds checks overflow.
Unsupported physical formats raise an error instead of being read as doubles.
Large strings are represented internally using OpenKL's string layout.

An empty batch is not an end-of-stream marker. Producer errors propagate;
partial data is not returned as a successful import. Empty streams retain
schema, and producer schemas/arrays/streams are released on success and error.
The native regression target exercises schema lifetime and error cleanup in
addition to Python interoperability checks.

This is a qualified CPU test scope, not proof of correctness for every API,
platform, numeric policy or GPU backend. GPU and distributed qualification
remain separate roadmap items.

Cross-path qualification
------------------------

Run ``PYTHONPATH=python python -m pytest tests/python/test_pipeline_conformance.py -q``
for the composed regressions. The following matrix records the local scope.

* **SQL** — Two native queries are checked against a separately populated
  SQLite database. The nullable fallback and DBAPI round trip distinguish
  missing cells from zero and empty strings, including integers above 2^53.
  An entirely null result column defaults to nullable float64 when DBAPI
  supplies no physical type. Mixed integer and real results promote to float64.
* **Lazy and spill** — In-memory, CSV and Parquet inputs use batch sizes
  1, 2, 3 and 32. Checks cover computed columns, filtering, independent
  limits, column order and disk sorting. Eager grouping retains null keys.
  The existing batch and spill grouping APIs exclude them.
* **Numbers** — Series and native float64 expressions are compared with NumPy
  for addition, subtraction, multiplication, division and remainder using
  relative tolerance 1e-14, zero absolute tolerance, matching NaNs and
  explicit zero signs. Float division uses IEEE results. Remainders follow
  the divisor's sign. A zero divisor produces NaN for floats and zero for
  signed integers. Integer Series modulo requires matching column types or
  a representable integral scalar. Mixed-type promotion is outside this check.
* **Specialized data** — Arrow timezone imports retain the instant in UTC
  nanoseconds, without retaining a zone label. Dedicated decimal, nested,
  categorical and temporal tests cover selected operations. Full timezone
  arithmetic and nested execution remain open.
* **Lifetime and recovery** — Concurrent collections from shared plans are
  checked after garbage collection. Native tests read mapped weights after
  closing the loader. Unaligned weights are copied. Partition tests inject
  replacement failures and verify that the prior checkpoint survives.
  Concurrent writers and arbitrary cancellation points remain unqualified.
* **Known pandas differences** — Python float and integer lists default to
  float32 and int32 respectively. Use explicitly typed arrays for wider
  values. Dictionary aggregation produces column names such as ``v_sum``.
  Three strict expected failures in ``test_differential.py`` track these
  differences. Changing these defaults requires a compatibility decision.

To repeat the native checks in an isolated build directory, run:

.. code-block:: sh

   cmake -S . -B build_asan -DCMAKE_BUILD_TYPE=Debug -DOPENKL_ENABLE_ASAN=ON
   cmake --build build_asan --parallel 4 --target openkl_cpp_tests openkl_device_runtime_tests openkl_backend_parity openkl_arrow_import_tests
   UBSAN_OPTIONS=halt_on_error=1 OPENKL_ENFORCE_PERFORMANCE_GATES=0 ctest --test-dir build_asan --output-on-failure

The full native suite uses shared memory. Backend tests skip devices that
are unavailable. A skipped backend provides no evidence of hardware parity.
