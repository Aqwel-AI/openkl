Out-of-core execution architecture (proposal)
=============================================

Status: proposal, 2026-11-15. Nothing here is implemented yet. It describes
what OpenKL needs so that data larger than RAM can be processed at native
speed through the normal ``LazyFrame`` and SQL APIs.

1. Where OpenKL stands today
----------------------------

"The pandas big-data problem" means four things. The table records how far
0.1.0 gets on each, measured on an Apple M4 Pro with 10,000,000 rows
(``k`` int64 with 100k distinct keys, ``v`` float64), CSV of 252 MB.

=============================== ============ ==================================
pandas limitation               OpenKL 0.1.0 Evidence
=============================== ============ ==================================
Speed on data that fits in RAM  Mostly yes   groupby-sum 0.08 s vs 0.14 s,
                                             merge 0.14 s vs 0.31 s, read_csv
                                             0.53 s vs 0.71 s. Sort is slower
                                             (2.03 s vs 1.27 s).
Data larger than RAM            **No**       Every main-API path materializes
                                             the full input (see below). Only
                                             ``DiskDataset`` is bounded, and it
                                             is SQLite: 8.8 s import plus 5.2 s
                                             groupby, against 0.08 s in memory.
Lazy / optimized queries        Partly       ``LazyFrame`` has a plan and
                                             pushdown rules, but every node
                                             runs eagerly on full DataFrames.
                                             ``scan_csv().filter(k<10)`` grew
                                             RSS by 441 MiB to return 10 rows.
Use of all CPU cores            Partly       Some aggregation kernels use a
                                             fixed 4 threads
                                             (``relational.cpp:537``); most
                                             operators are single-threaded.
=============================== ============ ==================================

``okl.sql`` copies every DataFrame into an in-memory SQLite database
(``analytics/sql.py:113``). The same groupby took 5.47 s through SQL against
0.08 s natively.

Why the existing "big data" pieces do not solve it:

* ``read_csv`` maps the file and builds one full ``Table``.
* ``LazyFrame.collect`` calls ``execute()`` on each node, and each node
  returns a complete ``DataFrame`` (``analytics/lazy.py``). Pushdown only
  shrinks the columns that get read.
* ``ParquetScanner.execute`` reads every surviving file and concatenates them
  (``analytics/scan.py:270``).
* ``groupby_spill``, ``external_sort`` and ``external_merge`` take a ``Table``
  that is already in memory. They spill intermediate state, but by then the
  input has already filled RAM.
* ``DiskDataset`` is bounded but row-oriented, single-threaded, CSV-only, and
  returns Python tuples.

The conclusion is that OpenKL is a faster in-memory engine than pandas for
several operations, but it does **not** yet solve larger-than-RAM data.

2. Target
---------

* Any ``LazyFrame`` or SQL query over CSV, Parquet or IPC runs within a
  configured memory budget, whatever the input size. Inputs must still fit
  on disk.
* At or above pandas speed in memory, and within roughly 2x of Polars and
  DuckDB out of core.
* One engine: ``LazyFrame``, ``okl.sql`` and the terminal ``/sql`` all compile
  to the same physical plan.
* CPU is the reference path. GPUs accelerate individual operators on batches
  and keep the current fallback and profiler-event contract.

3. Architecture
---------------

::

   Python API            LazyFrame  |  okl.sql(...)  |  terminal /sql
                              \            |            /
   Frontend              Logical plan (one IR, built in Python, sent to C++)
                                           |
   Optimizer (C++)       pushdown · pruning · join order · limit/top-k
                                           |
   Physical planner      pipelines split at breakers (aggregate, join build, sort)
                                           |
   Executor              morsel-driven scheduler on a work-stealing thread pool
        |                     |                         |
   Sources               Operators                  Sinks
   CSV chunked parser    Filter / Project           collect() -> DataFrame
   Parquet row groups    HashAggregate (spill)      iter_batches()
   IPC / Arrow stream    HashJoin (grace spill)     sink_parquet / sink_csv
   DataFrame (memory)    Sort (runs + k-way merge)
                         Limit / TopK
        \_____________________|_________________________/
                                           |
   Memory manager        global budget · reservations · spill to disk (IPC+zstd)
   Device layer          CPU kernels · optional Metal/CUDA/HIP per batch

3.1 Data unit: the batch
~~~~~~~~~~~~~~~~~~~~~~~~

* A ``RecordBatch`` holds 64K to 1M rows of Arrow-layout columns (data, validity
  bitmap, offsets). OpenKL already exports the Arrow C data and C stream
  interfaces (``c_data.cpp``), so the layout matches.
* ``Table`` becomes a ``ChunkedTable``: an ordered list of batches. Existing
  kernels keep working on one contiguous batch. ``collect()`` concatenates
  only at the end.
* Strings and categoricals carry per-batch dictionaries and are unified only
  where an operator needs it (joins, group keys).

3.2 Sources (streaming scanners)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **CSV.** Keep the ``mmap`` in ``csv_io.cpp``, but split the file into byte
  ranges aligned to record boundaries, with quote-aware boundary detection.
  Parse ranges in parallel and emit one batch per range. Push projection into
  the parser so it skips unneeded fields, and evaluate pushed-down predicates
  on each batch before emitting it.
* **Parquet.** Read one row group per morsel. Prune by file and partition
  (the logic in ``scan.py``) and by row-group min/max statistics. Decode only
  the projected columns.
* **IPC/Feather and in-memory DataFrames** are sliced into batches without
  copying.
* Each source is pull-based and bounded: it holds no more than
  ``prefetch_batches`` batches.

3.3 Logical plan and optimizer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Keep the Python ``LazyFrame`` API and its node types, but serialize the plan
  to a C++ IR instead of calling ``execute()`` in Python.
* Rules, in order: constant folding; predicate pushdown into sources;
  projection pushdown; limit and top-k pushdown; join reordering using the
  cardinality estimates in ``opt_join_order.cpp`` and ``opt_sketches.cpp``.
* ``explain()`` prints the physical plan, including which operators may spill
  and which device each one requested.

3.4 SQL frontend
~~~~~~~~~~~~~~~~

* Parse SQL into the same logical IR. A practical start is ``sqlglot`` to
  produce an AST, which is then lowered to the IR. A native parser can replace
  it later.
* Table names resolve to registered DataFrames, files or catalog entries,
  without copying.
* SQLite remains only as the backing store for ``DiskDataset``, kept for
  compatibility.

3.5 Executor
~~~~~~~~~~~~

* Use morsel-driven parallelism: each pipeline (source → filter → project →
  breaker sink) runs on N worker threads, and each thread pulls the next
  morsel. Thread count comes from ``okl.config`` and replaces the hard-coded
  4 threads.
* Pipeline breakers keep thread-local state (partial aggregates, hash table
  partitions, sorted runs) and merge it when the pipeline finishes.
* Operators use the vectorized expression kernels in ``expr.cpp`` on whole
  batches. The Python per-row paths are not used.
* Cancellation and errors propagate through the scheduler, so Ctrl+C in the
  terminal stops the workers.

3.6 Spilling operators
~~~~~~~~~~~~~~~~~~~~~~

These reuse the existing algorithms, fed from streams instead of full tables.

* **HashAggregate.** Radix-partition rows by key hash into 2^b partitions (the
  same idea as ``groupby_spill.cpp``). When a reservation is refused, write the
  largest partitions' partial states to disk, then re-aggregate each spilled
  partition on its own.
* **HashJoin.** Build on the smaller side, chosen by the optimizer. If the build
  side exceeds its budget, switch to a grace hash join: partition both sides to
  disk and join partition by partition, recursing on skewed partitions. Reuse
  the partitioning in ``spill.cpp:external_merge``.
* **Sort.** Sort each incoming chunk into a run that fits the budget, spill
  runs, then do a k-way merge (``spill.cpp:external_sort``). A top-k sort keeps
  only a heap.
* The spill format is Arrow IPC with zstd (``zstd_array.cpp``) in a per-query
  temp directory, deleted on success, failure and cancellation.

3.7 Memory manager
~~~~~~~~~~~~~~~~~~

* ``okl.config.memory_limit`` sets the budget, defaulting to 60% of physical
  memory or the cgroup limit, whichever is smaller.
* Operators call ``reserve(bytes)`` before growing state. A refusal triggers
  their spill path instead of an allocation.
* Batch buffers come from a tracked allocator, so accounting covers real
  buffers, not estimates.
* Disk usage is tracked too, and a spill-directory quota raises a clear error.
* This is a budget for the engine's own buffers. It is not an OS-level hard
  cap, and the docs should keep saying so.

3.8 Sinks
~~~~~~~~~

* ``collect()`` materializes the result and warns when the estimated result
  size is above the budget.
* ``iter_batches()`` streams results to Python as DataFrames or Arrow batches.
* ``sink_parquet(path)`` and ``sink_csv(path)`` stream results to disk, so
  pipelines from file to file never hold the full data in memory.

3.9 Devices
~~~~~~~~~~~

* GPU use is decided per operator per batch. Filter, project, arithmetic and
  partial aggregation can run on Metal, CUDA or HIP when the batch is large
  enough to cover the transfer cost. Otherwise they run on the CPU.
* Profiler events record the device that actually ran each batch, which keeps
  today's contract.
* Out-of-core state (spill partitions, sorted runs) always lives in host memory
  and on disk.

3.10 Distributed (later)
~~~~~~~~~~~~~~~~~~~~~~~~

* Add an ``Exchange`` operator that hash-partitions batches between workers.
  The same physical plan then runs on several processes or on Ray, through
  the existing ``.[ray]`` extra.
* Start this only after single-node out-of-core execution is qualified.

4. Phases and acceptance gates
------------------------------

Each phase ends with evidence recorded in the style of ``big_data.rst``:
commit, platform, data size, peak RSS and time.

1. **Batches and streaming scans.** Add ``RecordBatch``/``ChunkedTable``,
   chunked parallel CSV and row-group Parquet sources, and ``iter_batches``.
   *Gate:* ``scan_csv(f).filter(...).select(...)`` streamed to
   ``sink_parquet`` over a file 5x larger than a cgroup memory limit, with
   zero swap.
2. **Native plan, executor and thread pool.** Lower ``LazyFrame`` to C++, add
   the morsel scheduler, and vectorize filter and project.
   *Gate:* results identical to the current eager path in the differential
   test suite, and filter/project scaling across cores.
3. **Spilling aggregate, join and sort, plus the memory manager.**
   *Gate:* run ``scripts/qualify_disk_dataset.py`` through ``LazyFrame``
   instead of SQLite, under the same 192 MiB cgroup with zero swap. Then run
   TPC-H SF10 (about 10 GB) under a 2 GiB limit.
4. **SQL on the native engine.** Route ``okl.sql`` and ``/sql`` through the
   IR.
   *Gate:* ``tpch_benchmark.py`` queries pass. The 10M-row SQL groupby falls
   from 5.47 s to within 1.5x of the native groupby.
5. **GPU batch operators, then the distributed exchange.**

5. Benchmarks to publish
------------------------

* In memory: 1M, 10M and 100M rows against pandas, Polars and DuckDB, covering
  groupby, join, sort, filter and CSV/Parquet read.
* Out of core: TPC-H SF10 and SF100 under fixed cgroup limits, recording
  completion, time, peak RSS and spill bytes. Show pandas as "OOM" where it
  fails; that is the headline result for this work.
* Record losses as well as wins, as the README does today.

6. Risks
--------

* Scope. Polars and DuckDB already ship this design. OpenKL's advantage has to
  come from one API across CPU, Metal, CUDA and HIP, and from the workflows,
  not from out-of-core execution alone. Keep the engine small and well tested
  rather than broad.
* Correctness under spill. Every spilling operator needs tests that force a
  tiny budget, so the spill path runs on every CI run.
* Sort is already slower than pandas in memory. Fix the in-memory sort kernel
  (parallel radix sort for fixed-width keys) before building runs on top of it.
