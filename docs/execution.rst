Execution reports, strict devices and disk batches
==================================================

Query execution reports
-----------------------

``LazyFrame.analyze()`` executes the plan once and returns a ``WorkflowReport``
containing ``data``, the optimized plan, total host wall time and an
``operations`` list in execution order. It copies plan nodes before optimizing,
so inspecting a query does not change the original plan.

.. code-block:: python

   import openkl as okl

   query = (okl.DataFrame({"region": ["east", "west", "east"],
                          "amount": [10., 20., 30.]}).lazy()
            .filter(okl.col("amount") > 10)
            .groupby("region").agg({"amount": "sum"}))
   report = query.analyze(device="cpu")
   print(report["data"])
   report.to_json("query.json")
   report.to_html("query.html")
   print(query.explain(analyze=True, device="cpu"))

Each node reports input/output row counts, host wall time excluding child
execution, output buffer bytes for supported numeric buffers, recorded devices,
fallback reasons and native events. No recorded event means ``unrecorded``;
buffer placement is not evidence that a kernel ran on that device. Peak memory
is unknown. String/object footprints may be unknown. Output buffer bytes are
not peak memory or process RSS. Host enqueue timings are not GPU completion
timings; synchronize asynchronous work when measuring end-to-end execution.

For ordinary array or workflow execution, use ``profile`` and optional stages:

.. code-block:: python

   with okl.profile() as session:
       with session.stage("addition"):
           a = okl.array([1., 2.], dtype="float32", device="cpu")
           result = (a + a).to_numpy()
   execution = session.execution_report()
   execution.to_json("execution.json")
   execution.to_html("execution.html")

Reports include events outside named stages. Finished sessions keep a detached
snapshot even after another session clears the native recorder. Unknown native
row counts and memory measurements stay null. The recorder is process-wide;
profile sessions must not overlap or nest. Event durations may overlap and
must not be summed as elapsed wall time. Dropped-event counts are included.

Strict device execution
------------------------

.. code-block:: python

   with okl.device("metal", strict=True):
       a = okl.array([1., 2.], dtype="float32", device="metal")
       result = (a + a).to_numpy()

Use an explicit ``cpu``, ``metal``, ``cuda`` or ``hip`` device. An unavailable
backend raises on entering the context. ``auto`` and generic ``gpu`` are
rejected in strict mode because they do not specify an execution target.
Default contexts still permit CPU fallback.

Strict GPU execution currently qualifies NDArray addition, subtraction,
multiplication, division and 2-D float32 matrix multiplication. Native dispatch
checks dtype/layout support and rejects CPU fallback before running its CPU
kernel. Operands are aligned to the requested backend. Other public NDArray
compute methods conservatively raise, including reductions, scalar helpers,
transcendentals and in-place operators. Use array-array operators for supported
arithmetic. Host construction, explicit transfers, readback and metadata/view
operations are allowed; they do not promise GPU execution. A GPU allocation
failure cannot silently change a requested GPU allocation to CPU storage.

DataFrame/Series compute, custom workflows, SQL and lazy execution are not
qualified for strict GPU mode and raise. Plan construction via ``df.lazy()``
is allowed. This policy covers the public NDArray/DataFrame/Series methods,
SQL and lazy execution; direct ``_openkl`` calls and experimental extension
modules are outside this policy. Strict CPU contexts permit CPU operations.
Core NumPy-style helpers also reject unqualified direct native calls such as
concatenation. NumPy submodules and experimental extensions are outside this
policy. Python policies use context variables and synchronize the native policy on
method entry. Contexts restore the enclosing policy after errors and support
``async with``. Newly spawned threads do not inherit a strict policy.

Disk-backed lazy execution
---------------------------

Install ``openkl[cloud]`` for PyArrow. ``collect_batches`` reads CSV and Parquet
in batches and supports filtering, projection, computed columns and independent
limits at each plan position. Multi-file Parquet scans include Hive partition
columns and supported partition/row-group pruning.

Set ``spill=True`` to execute blocking operators through a temporary on-disk
SQLite database on the CPU:

.. code-block:: python

   query = (okl.scan_parquet("orders.parquet")
            .join(okl.scan_parquet("customers.parquet"), on="customer")
            .groupby("region").agg({"amount": "sum"})
            .sort("amount_sum", ascending=False))
   batches = query.collect_batches(batch_size=4096, spill=True,
                                   memory_budget_bytes=8 * 1024 * 1024,
                                   temp_dir="/tmp")
   try:
       for batch in batches:
           print(batch)
   finally:
       batches.close()

The iterator does not collect all inputs or the final output into an eager
frame. SQLite builds disk-backed tables and indexes for joins and performs
sorts and grouping with file-backed temporary storage. Supported joins are
inner, left, right, outer and cross, with explicit single or composite keys.
Null join keys match null keys. Overlapping names use ``_x``/``_y`` suffixes;
ambiguous suffix collisions raise. Join key Arrow types must match. Inner/left
joins preserve left source order and right duplicate order. Outer results
append unmatched right rows; their ordering is not pandas' sorted outer-key
order. Cross joins ignore key arguments.

``openkl.storage.write_lazy_parquet(query, "result.parquet", spill=True,
batch_size=4096, memory_budget_bytes=8 * 1024 * 1024)`` writes the same batch
stream to a Parquet file and publishes it after successful completion. It
requires a new output path and currently rejects empty results without a
known emitted schema. It closes the batch iterator on success or failure.

Grouped ``sum``, ``count``, ``mean``, ``min`` and ``max`` skip missing values;
null group keys are excluded. All-missing sums/counts are zero; means/min/max
are null. Group output follows first appearance. Signed integer sums use
SQLite's 64-bit accumulator and raise on overflow. Supported spill columns are
signed integers, floats, booleans and strings. Nested, unsigned, decimal and
timestamp columns raise rather than being silently coerced. Unsupported
operators/scan sources raise ``NotImplementedError``. This is an explicit
SQLite CPU spill path, not a native streaming GPU engine.

Without ``spill=True``, basic grouping retains a Python key-state map. With a
budget, an estimate of that state is checked and oversized maps raise with
guidance to enable spilling.

``batch_size`` bounds output rows. ``memory_budget_bytes`` checks Arrow batch
payloads and configures SQLite's page cache; it is **not a hard process memory
limit**. Python objects, input decoders, indexes, and transient transformations
also allocate memory. A single oversized batch raises ``MemoryError``; reduce
``batch_size`` or project fewer columns. Input DataFrame scans already occupy
memory. CSV block sizing does not establish a global schema: provide files
whose types remain valid for the Arrow reader's inferred schema.

Temporary query directories are removed on completion, exceptions and explicit
iterator close. Close a partially consumed generator (or use
``contextlib.closing``) to release files promptly. Disk capacity must accommodate
inputs, indexes, intermediate operators and join expansion. ``collect`` and
``analyze`` remain eager; ``analyze`` does not profile this spill path.

Revenue audit showcase
-----------------------

From the repository root:

.. code-block:: sh

   python -m pip install pandas
   PYTHONPATH=python python examples/15_revenue_audit_showcase.py --output /tmp/revenue-audit

Open ``/tmp/revenue-audit/index.html``. The example loads four shipped CSV
snapshots, validates nonnegative amounts, retains rejected orders, traces a
checked many-to-one join, explains revenue changes using source order IDs,
checks totals independently against pandas, and exports linked HTML/JSON/CSV
artifacts. East loses 80, North gains 9 and West stays at 100. Re-running into
the same directory replaces the named example artifacts.
