OpenKL 0.1.0 release notes
==========================

Status: unreleased. This is the first public alpha release. Before 1.0,
minor releases may include breaking API changes; see the
`API stability policy <API_STABILITY.rst>`_.

Highlights
----------

* A C++17-backed Python package with CPU arrays, Series, DataFrames, common
  relational operations, and SQL for documented single-table queries.
* CSV ingestion, optional Arrow/Parquet and lakehouse integrations, and
  interop paths for NumPy, pandas, and Arrow where available.
* Audited data workflows for profiling, validation, cleaning, comparisons,
  joins, events, and dataset preparation. Workflow reports expose results and
  recorded changes.
* Selected Apple Metal, NVIDIA CUDA, and experimental AMD HIP kernels. The
  CPU is the qualified baseline; availability does not mean every operation
  executes on an accelerator.
* Reproducible benchmark scripts for common operations and custom workflows.
* Per-operator query reports, strict device contexts for qualified NDArray
  kernels, and CPU disk-backed lazy joins, grouping and sorting. See the
  `execution guide <execution.rst>`_ and `capability matrix <CAPABILITIES.rst>`_.

Behavior and compatibility
--------------------------

* CSV inference selects integer, floating-point, or string columns. The
  reader supports quoted fields and preserves integer values beyond the
  single-precision range.
* Grouped reductions skip missing values, joins preserve the documented row
  order, and NaN sorts last in the tested cases.
* OpenKL is not a drop-in pandas replacement. Check the README's usage,
  performance, and limitations sections before migrating a workload.

Known limits
------------

* CUDA and HIP are not yet hardware-qualified; native Windows is unsupported.
* SQL has a native subset of qualified inner joins and ``HAVING``. Unsupported
  query shapes and expressions use the in-memory SQLite fallback.
* Larger-than-RAM queries require a supported batch/disk path. Lazy
  ``collect_batches(spill=True)`` uses SQLite files for joins, grouping and
  sorting. Batch budgets do not cap process RSS; eager collection still
  materializes intermediates.
* The broader analytics, storage, ML, vector, distributed, and research APIs
  have feature-specific maturity and dependency limits.

Installation, a first DataFrame workflow, device reporting, and optional
dependencies are covered in the `Getting Started guide
<getting_started.rst>`_.
