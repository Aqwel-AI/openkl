Operation and backend capabilities
===================================

This matrix describes execution paths, not a guarantee that every input uses
a GPU. CPU on macOS/Linux is the qualified baseline. CUDA and HIP paths remain
unqualified on hardware. Use profiler events to inspect actual execution.

.. list-table::
   :header-rows: 1
   :widths: 29 20 22 29

   * - Operation
     - CPU
     - GPU
     - Batches / fallback
   * - NDArray float32 add/sub/mul/div
     - Native
     - Metal/CUDA/HIP kernels
     - CPU for unsupported dtype/layout
   * - NDArray 2-D float32 matmul
     - Native
     - Metal/CUDA/HIP kernels
     - CPU for unsupported dtype/layout
   * - Other NDArray operations
     - Operation dependent
     - Operation dependent
     - Strict GPU rejects unqualified methods
   * - DataFrame filter/sort/groupby
     - Native baseline
     - Selected paths only
     - CPU remains the baseline
   * - DataFrame merge
     - Native baseline
     - No general guarantee
     - Explicit external merge API
   * - SQL single-table analytics
     - Native supported syntax
     - No GPU guarantee
     - Unsupported syntax uses SQLite
   * - SQL qualified inner JOIN/HAVING
     - Native supported subset
     - No GPU guarantee
     - Other forms use SQLite
   * - CSV/Parquet scan
     - CPU
     - No native GPU decoder
     - Arrow batches; PyArrow required
   * - Multi-file/Hive Parquet scan
     - CPU
     - No native GPU decoder
     - Batch reads and pruning
   * - Lazy filter/project/with-column
     - CPU
     - No strict GPU support
     - Batch transformations
   * - Lazy limit
     - CPU
     - No strict GPU support
     - Independent limit at each position
   * - Lazy sum/count/mean/min/max
     - CPU
     - No strict GPU support
     - spill=True: SQLite disk grouping
   * - Lazy inner/left/right/outer/cross
     - CPU
     - No strict GPU support
     - spill=True: SQLite disk join
   * - Lazy sort
     - CPU
     - No strict GPU support
     - spill=True: SQLite disk sort
   * - Lazy collect/analyze
     - Eager per node
     - No strict GPU support
     - Full intermediates materialized
   * - Profile session
     - Native event recorder
     - Records available events
     - Unknown measurements stay null


``spill=True`` supports scalar signed integers, floats, booleans and strings.
It is an explicit SQLite backend, separate from OpenKL's native eager kernels.
``memory_budget_bytes`` caps batch payloads and configures the SQLite cache;
it does not bound process RSS. Batch and spill execution accept only ``cpu``/``auto``. See ``execution.rst`` for exact semantics,
cleanup, strict-device coverage and executable examples.

SQL's native path is a supported syntax subset, not a full ANSI SQL engine.
See ``python/openkl/analytics/sql_native.py`` and its regression tests for
accepted forms. Unsupported expressions, join forms and query shapes may copy
inputs into the existing in-memory SQLite fallback. That fallback is separate
from the disk-backed lazy spill API.

The API is alpha. Platform qualifications are listed in ``API_STABILITY.rst``.
