API stability and support policy
=================================

OpenKL is version 0.1.0 alpha. **No API is covered by a pre-1.0 compatibility
guarantee.** Minor releases may change public names, arguments, behavior, and
serialized formats. The package metadata and tests describe current support;
they do not imply pandas API compatibility.

Recommended starting surface
----------------------------

The following small surface is the recommended place to start for ordinary
CPU data work. It is the focus of current examples and regression tests, but
may still change before 1.0:

* ``openkl.DataFrame`` and ``openkl.Series`` for in-memory tabular data.
* ``openkl.read_csv`` for inferred CSV input.
* DataFrame filtering, sorting, grouping, and joins.
* ``openkl.sql`` for documented SQL operations.
* ``to_numpy()``, ``to_list()``, and ``to_pandas()`` for interop.

This core surface has runtime and typing smoke checks in CI. The wider
top-level namespace and research modules are not comprehensively type-checked.
The checks describe current behavior; they do not create a compatibility
guarantee before 1.0.

The ``openkl.analytics``, ``openkl.storage``, ``openkl.vector``, ``openkl.ml``,
``openkl.distributed``, and ``df.custom`` workflow surfaces are broader and
have feature-specific dependency, backend, and maturity limits. Check the
function documentation and the optional dependency groups before adopting one
in production. Research and accelerator modules are experimental unless the
README explicitly says the relevant path has been qualified.

Change and deprecation practice
-------------------------------

For each release, ``CHANGELOG.md`` records user-visible additions, changes,
fixes, and removals. Before 1.0, maintainers may make breaking changes in a
minor release; they should document migrations in the changelog and update the
examples and typing stubs in the same change. A deprecation period is not
promised for alpha APIs. After 1.0, compatibility guarantees will be published
here before they take effect.

Version, build, and backend checks:

.. code-block:: python

   import openkl as okl

   print(okl.__version__)
   print(okl.backend_info())
   print(okl.is_metal_available(), okl.is_cuda_available(), okl.is_hip_available())

Availability only reports a backend; individual operations can fall back to
the CPU. Use the profiler when the actual execution device matters, or an
explicit ``device("metal", strict=True)`` context for the qualified NDArray
methods. See the `execution guide <execution.rst>`_ for strict policy coverage,
query reports and disk batches, and the `capability matrix <CAPABILITIES.rst>`_
for per-operation execution paths.

Tested platforms
----------------

The current repository declares Python 3.10 and newer. Release wheel builds
target CPython 3.10 through 3.13 on Linux x86_64 and aarch64, and macOS arm64
and x86_64. The regular CI test matrix currently runs Python 3.11 and 3.12 on
macOS and Linux. The wheel build workflow performs release smoke tests for its
matrix; this does not mean every optional integration or accelerator kernel
has been qualified on every combination.

The CPU path on macOS and Linux is the qualified baseline. CUDA and HIP are
not yet hardware-qualified. Native Windows is unsupported; WSL2 is the
documented alternative. Consult the repository's current CI and wheel
workflows because support matrices can change.
