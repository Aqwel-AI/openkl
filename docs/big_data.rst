Disk-backed analytics (experimental)
====================================

``DiskDataset`` provides an explicit CPU path for datasets that do not fit in
RAM. It streams CSV records into a persistent SQLite database and returns SQL
results in batches. Filtering, grouped aggregates, joins, and sorting follow
SQLite semantics. This path uses Python's standard-library SQLite engine and
does not execute OpenKL GPU kernels.

Queries run in a separate read-only process, with a SQLite soft heap target
that encourages early spill. Isolation keeps that process-wide SQLite setting
from changing the application's other database connections. Closing the batch
context also stops the worker, including after early termination.
See SQLite's `soft heap limit documentation
<https://www.sqlite.org/pragma.html#pragma_soft_heap_limit>`_ for the underlying
best-effort setting.

Example::

    from openkl import DiskDataset

    with DiskDataset("sales.sqlite", cache_mib=16) as dataset:
        dataset.import_csv("sales.csv", "sales", {
            "customer": "int64", "amount": "float64", "region": "string",
        })
        with dataset.query_batches(
            "SELECT region, SUM(amount) FROM sales GROUP BY region ORDER BY region",
            batch_size=1024,
        ) as batches:
            for batch in batches:
                for region, total in batch:
                    print(region, total)

Import creates a new table atomically; an existing table causes an error.
Reopen the database to query previously imported tables. Invalid input rolls
back the entire import, including completed batches. CSV headers must match
schema order exactly. Supported input types are signed int64, finite float64,
and UTF-8 strings. Empty fields become SQL NULL by default; override
``null_values`` to preserve empty strings. Query results are Python tuples,
preserving integers and NULL without conversion through floating-point arrays.

Keep results streamed: collecting every batch into a list consumes memory
proportional to the result. One query context may be active per dataset; close
it before importing or starting another. Do not share a dataset across threads.
Queries accept bound parameters and are restricted to read-only statements.
This is an analytics API, not a sandbox for hostile SQL.

Memory, disk, and compatibility limits
--------------------------------------

``cache_mib`` tunes SQLite's page cache; it does not cap total process memory.
Temporary operations use file-backed storage, but SQLite and the OS can still
allocate memory. The worker's soft heap target is twice ``cache_mib`` and is
not a hard cap. Ingestion also depends on batch size and the largest record.
Use an OS/container memory limit when a hard cap is required. Provision disk
space for input, database, rollback journals, and temporary sorting/grouping
files. Disk exhaustion raises an error; no total disk quota is implemented.

Integer SQL division truncates. Integer SUM overflow raises an exception.
Floating-point sums can round; use suitable tolerances. SQL NULL semantics
differ from pandas. Timestamps, decimal types, nested arrays, automatic schema
inference, Parquet ingestion, and automatic CPU/GPU routing are not provided by
this API. It is not a drop-in pandas replacement.

Existing ``LazyFrame.collect`` and native external-sort/join APIs can still
materialize full inputs or intermediate results. Their names do not establish
end-to-end memory-bounded execution. Use the explicit disk-backed path when
working beyond RAM and qualify your actual workload.

``scripts/qualify_disk_dataset.py`` verifies grouped integer sums, a complete
wide sort, and a join/filter aggregate against independent expected results.
Run it with an installed wheel inside a Linux container with memory and swap
limits. Its JSON report records input size, logical data size, database size,
peak RSS, and elapsed time. A successful small run alone is not a beyond-RAM
qualification.
Pass ``--require-beyond-ram`` to require a cgroup v2 memory cap below both the
logical data size and generated CSV size, with zero swap. The release workflow
runs this check against an installed Linux wheel using
``scripts/Dockerfile.disk-qualification``.

Recorded qualification, 2026-11-02
----------------------------------

A Debian 12/Linux ARM64 CPython 3.12 installed wheel processed 4,000,000 rows
with eight int64 columns under a 192 MiB cgroup v2 limit and zero swap. Input
CSV size was 279,111,138 bytes; logical int64 data size was 256,000,000 bytes.
Exact grouped sums, every field of the complete descending wide sort, and a
join/filter aggregate passed. The resulting database occupied 182,657,024 bytes.
One local run took 20.7 seconds, including generation and ingestion; this is
qualification evidence, not a general performance comparison with pandas.

The earlier single-process query implementation was killed during a wide sort
under the same limit. The qualified implementation isolates queries in a worker
with its own SQLite soft heap target. This evidence does not establish arbitrary
SQL, larger-scale, Parquet, distributed, or GPU execution guarantees.

Final LAPACK-enabled wheels also passed the workload with periodic fixture-file
syncing: one Linux-local run took 21.5 seconds and a repeat on mounted storage
with default thread settings took 18.4 seconds. The generator syncs every
65,536 rows because dirty fixture pages are charged to the container's memory
budget too. Unsynced fixture generation caused OOM kills before analytics in a
diagnostic run; those are not counted as successful qualifications. Final
reports also include the complete cgroup memory high-water mark where available.
