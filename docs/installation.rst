Installation and first steps
============================

The initial declared Python floor is 3.10. The configured release wheel matrix
covers CPython 3.10--3.13, Linux x86_64/aarch64 and macOS arm64/x86_64.
Native Windows is not supported: POSIX APIs and Decimal128 need portability
work. Use a Linux environment such as WSL2 on Windows.
This is a build/test target matrix, not a claim that all combinations
have passed. Consult `support.rst <support.rst>`_ before selecting a platform.

Source installation
-------------------

.. code-block:: sh

   python -m pip install .

The build requires a C++17 toolchain. On macOS, install the Xcode command-line
tools. On Debian/Ubuntu, install ``g++``, ``make``, and ``zlib1g-dev``. Zlib headers
and libraries are required by the native build on supported platforms.
Python build isolation supplies CMake, Ninja, and pybind11; it does not install
the OS compiler or a GPU vendor SDK.

Native decompositions on Linux can use an LP64 system LAPACK. On Debian/Ubuntu,
also install ``liblapacke-dev`` (including ``lapack.h`` and LAPACK libraries).
Configure with ``-DOPENKL_REQUIRE_LAPACK=ON`` to make missing dependencies a build
error, or ``-DOPENKL_USE_SYSTEM_LAPACK=OFF`` to disable system discovery. For pip
builds pass these through ``CMAKE_ARGS``. CMake 3.22 or newer is required.
macOS uses Accelerate. A build without LAPACK raises explicit errors for
decompositions; it still supports the basic CPU array and disk-dataset paths.

Set ``CMAKE_BUILD_PARALLEL_LEVEL`` to bound compilation parallelism. The default
packaging build uses up to four jobs. Packaging builds into a private staging
directory; binaries from another Python installation are not reused.

CUDA/HIP require the relevant vendor toolchain/runtime and separate hardware
qualification. The ``cuda`` extra currently does not install a CUDA SDK.
HIP is experimental and its native CMake path currently targets Linux.

Install an artifact
-------------------

.. code-block:: sh

   python -m pip install /path/to/openkl-version-python-platform.whl
   python -m pip check
   openkl --version

Wheel Python/ABI/platform tags must match the installation environment. A local
macOS 27 ARM64 wheel does not establish compatibility with an older macOS host,
an Intel Mac, or another Python minor version.

Validate your environment
-------------------------

.. code-block:: python

   import openkl as okl

   print(okl.__version__)
   print(okl.backend_info())
   print(okl.is_metal_available())
   print(okl.is_cuda_available())
   print(okl.is_hip_available())

Use ``device="cpu"`` for the baseline examples. A successful import or a GPU
device label is not proof of native GPU execution. Inspect profiler events for
the tested operation:

.. code-block:: python

   import numpy as np
   import openkl as okl

   a = okl.array(np.ones(16, dtype=np.float32), dtype="float32", device="cpu")
   with okl.device("cpu"), okl.profile() as session:
       result = a + a
   print(result.to_numpy())
   print(session.events())

Optional dependencies
---------------------

Install ``.[cloud]`` from a checkout for PyArrow/Delta/Iceberg integrations,
``.[ml]`` for the listed ML integrations, and ``.[ray]`` for Ray. Each optional
integration has its own dependency and platform limitations; installing an
extra does not qualify every operation in that category.

Troubleshooting
---------------

* Missing compiler: install the OS C++ toolchain, then retry the isolated build.
* Missing optional library: install the extra identified by the failing operation.
* GPU unavailable: query the backend helpers and use CPU until driver/runtime
  and hardware support are established.
* Importing an unexpected checkout: inspect ``openkl.__file__`` and remove
  unintended ``PYTHONPATH``/editable-install interference.
* Native crash or wrong result: include a minimal reproduction, dtype/shape,
  requested backend, actual profiler backend, and environment information in a
  bug report. Do not submit confidential datasets or credentials.
