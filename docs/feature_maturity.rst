Feature maturity map
====================

OpenKL 3.2.0 is experimental. This map is an orientation guide, not a promise
that every operation in a category works on every platform. For exact dtype,
device and qualification details, see ``support.rst`` and ``installation.rst``.

* **Baseline** means the project identifies this as a core path and has recorded
  checks for selected cases. It does not mean production certification.
* **Experimental** means useful functionality exists but coverage or platform
  qualification has significant limits.
* **Research** means the repository contains advanced implementations without a
  broad support or production-readiness claim.

========================= ============== ======================================
Area                      Maturity       Scope and evidence
========================= ============== ======================================
CPU arrays and columns    Baseline       Selected numerical and dtype tests;
                                         see ``support.rst`` for limits.
DataFrames and SQL        Baseline       Core eager and SQL examples and tests;
                                         pandas differences are documented.
Custom workflows          Experimental   CPU only; reports materialize in host
                                         memory. See ``custom_workflows.rst``.
Metal                     Experimental   Selected Float32 paths tested on M4
                                         Pro; other paths can fall back to CPU.
CUDA and HIP              Experimental   Selected native paths exist; physical
                                         hardware qualification remains pending.
Disk-backed CSV           Experimental   Explicit CPU/SQLite path with recorded
                                         workload qualification; see
                                         ``big_data.rst`` for memory limits.
Terminal and CLI          Experimental   Local execution with user permissions;
                                         see ``terminal.rst`` and ``security.rst``.
Optional integrations     Experimental   Dependency availability alone does not
                                         qualify all operations or platforms.
Advanced modules          Research       Distributed, ML, serving, compiler,
                                         vector and specialized storage modules
                                         need their own qualification.
========================= ============== ======================================

For GPU calls, a requested device is a preference, not proof of kernel execution.
Use profiler events to inspect actual execution. Recorded validation is scoped
to the exact environments and inputs described in ``support.rst``.
