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

HTML exports and notebook displays now show a visual execution report. Each
operator has a host-duration bar, measured row counts and buffer sizes, and
expandable native backend, transfer and fallback telemetry. Input links connect
operators to their measured dependencies, including both sides of a join.
The ``input_nodes`` field contains those dependency IDs; source nodes have no
inputs. Bars compare operator host duration with total session wall time and do
not represent a scheduled GPU timeline.

``session.execution_report()`` and ``session.workflow_report()`` use the same
view for named stages. Execution reports also list all native events, including
those outside named stages. Exports work offline without JavaScript. JSON
keeps the existing workflow-report envelope, and ``to_html(fields=[...])``
retains the generic field-selected export. Visual exports contain execution
metadata rather than result-frame cells. A dropped-event warning indicates
incomplete telemetry.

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

Memory diagnostics
------------------

Pass a positive ``memory_warning_bytes`` threshold to ``analyze`` to flag
large measured output payloads:

.. code-block:: python

   report = query.analyze(device="cpu", memory_warning_bytes=64 * 1024 * 1024)
   report.to_html("query-memory.html")
   print(report["memory_diagnostics"]["warnings"])

The report ranks node outputs by ``known_output_bytes`` and includes
``output_column_bytes`` and ``unknown_buffer_columns`` for each operator.
For mixed numeric/text outputs, known numeric payloads remain available even
when the complete ``output_buffer_bytes`` value is unknown. A warning is
reported only when the known payload exceeds the threshold. Without a
threshold, ranking and coverage diagnostics are still available.

This is post-execution measurement, not a preflight estimate or an allocation
limit. The query still materializes its intermediates. Logical payloads can
share storage and must not be summed as peak memory. Validity buffers,
allocator overhead and temporary workspaces are excluded; string/object
payloads remain unknown. Peak memory and process RSS remain unmeasured.

Large-output diagnostics suggest early projections and filters, incremental
consumption of supported ``collect_batches`` plans, and CPU ``spill=True``
for supported blocking operators. These are suggestions, not automatic plan
changes or guarantees of streaming compatibility. PyArrow and temporary disk
space are required for disk spill. Do not concatenate every yielded batch if
the goal is to reduce retained memory. Batch budgets do not cap process RSS.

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

Native CPU batches
------------------

Use ``engine="native"`` to compile a row-local pipeline once per iterator.
For example, consume matching rows as they arrive:

.. code-block:: python

   import openkl as okl

   orders = okl.scan_parquet("orders.parquet")
   query = (orders.filter(okl.col("quantity") > 0)
            .with_columns((okl.col("quantity") * okl.col("price")).alias("amount"))
            .select("amount").limit(10000))
   for batch in query.collect_batches(engine="native", batch_size=4096):
       print(len(batch))

C++ slices an existing CPU frame and processes each slice. CSV and Parquet
use PyArrow for decoding and pass each bounded input batch to C++. Filters,
projections, computed columns and independent limits execute in plan order.
Sibling expressions see the same input. Null predicates exclude rows.
The iterator skips empty outputs and stops pulling batches at a limit.

Supported columns include int32, int64, uint8, float32, float64, strings
and booleans. Use numeric +, -, *, / and %, comparisons, and mask operators
&, | and ^. Native integer addition, subtraction and multiplication use
checked int64 results. Floating arithmetic uses float64. Use unique output
names. Unsupported operators raise. The default ``engine="python"`` supports
additional expressions, grouping and spill.

The row bound applies to execution batches. The original frame, decoder
buffers, variable-width cells and outputs retained by callers consume
additional memory. Consume results incrementally to avoid retaining them.

Allocation budgets
------------------

Use ``AllocationBudget`` to cap the total aligned size of new OpenKL-owned
``Buffer`` allocations that are live at the same time on the calling thread.

.. code-block:: python

   import openkl as okl

   with okl.AllocationBudget(8 * 1024 * 1024) as budget:
       for batch in query.collect_batches(engine="native", batch_size=4096):
           print(len(batch))
           del batch
   print(budget.peak_bytes, budget.live_bytes, budget.rejections)

Positive integer limits are in bytes. Each nonempty buffer rounds up to a
multiple of 64 bytes. A request that would exceed any active limit raises
``MemoryError`` before allocation. The error reports the request, current
usage and limit. Reduce the batch size or release retained outputs to retry.
Large table filters run on the calling thread while a budget is active.

Shared references charge once. A buffer stays charged until its final owner
releases it, even after the scope exits. Nested scopes charge all enclosing
budgets. Reusing a budget retains its counters and existing charges.

For a single iterator, ``collect_batches(engine="native", memory_budget_bytes=N)``
activates a private budget only while producing each batch. Caller allocations
between reads are excluded. Retained output batches still count, including
the previous loop variable while the next batch is built. File readers also
check individual Arrow payload sizes. The default Python engine retains its
existing payload and spill checks.

The limit excludes existing inputs, borrowed buffers, mapped files, Python
and Arrow storage, native containers and scratch space outside ``Buffer``,
other threads, allocator overhead and backend caches. It measures logical
buffer lifetimes. Physical GPU storage may outlive a submitted operation.
Process RSS can exceed the limit. Tiered arrays use a separate memory policy.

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
