OpenKL
======

OpenKL is an experimental numerical and columnar analytics library with a C++17
core, Python arrays/DataFrames, SQL, and an interactive terminal workspace.
CPU execution is the baseline; selected operations also have Metal, CUDA, and
experimental HIP implementations. Backend availability is not a guarantee that
every operation executes on that backend.

Start here
----------

* `0.1.0 release notes <https://github.com/Aksel588/openkl/blob/main/docs/release_0_1_0.rst>`_
* `Installation and first steps <https://github.com/Aksel588/openkl/blob/main/docs/installation.rst>`_
* `Operations, dtypes, backends, and qualification status <https://github.com/Aksel588/openkl/blob/main/docs/support.rst>`_
* `Feature maturity map <https://github.com/Aksel588/openkl/blob/main/docs/feature_maturity.rst>`_
* `Project roadmap <https://github.com/Aksel588/openkl/blob/main/docs/project_roadmap.rst>`_
* `Improvement plan: what was fixed and what is next <https://github.com/Aksel588/openkl/blob/main/docs/improvement_plan.rst>`_
* `Benchmarks against pandas, Polars and DuckDB <https://github.com/Aksel588/openkl/blob/main/README.md#where-it-is-faster-and-where-it-is-not>`_
* `Terminal workspace <https://github.com/Aksel588/openkl/blob/main/docs/terminal.rst>`_
* `Disk-backed CSV analytics and memory limits <https://github.com/Aksel588/openkl/blob/main/docs/big_data.rst>`_
* `Data diagnostics, outlier scores, and event sessions <https://github.com/Aksel588/openkl/blob/main/docs/data_diagnostics.rst>`_
* `30 custom data workflows: validation, cleaning, events, comparisons, and ML datasets <https://github.com/Aksel588/openkl/blob/main/docs/custom_workflows.rst>`_
* `Reusable cleaning, reports, checked joins, monitoring, and uncertainty <https://github.com/Aksel588/openkl/blob/main/docs/reusable_workflows.rst>`_
* `Workflow benchmark measurements and methodology <https://github.com/Aksel588/openkl/blob/main/docs/workflow_benchmarks.rst>`_
* `Contributing and running checks <https://github.com/Aksel588/openkl/blob/main/docs/contributing.rst>`_
* `Licensing and dependency inventory <https://github.com/Aksel588/openkl/blob/main/docs/licensing.rst>`_
* `Security boundaries and reporting <https://github.com/Aksel588/openkl/blob/main/docs/security.rst>`_

The project is preparing a public release. Windows, other Python/architecture
combinations, and discrete-GPU execution must pass their release gates before
being advertised as qualified. The repository also contains research modules;
their presence does not imply production readiness. See the support document
for the scope of actual validation and remaining limitations.

Install from this checkout
--------------------------

Use Python 3.10 or newer and a C++17 compiler. macOS source builds require the
Xcode command-line tools. Linux source builds require a C++ compiler, standard
development headers, and zlib development files. Build isolation installs CMake,
Ninja, and pybind11.

.. code-block:: sh

   python -m venv .venv
   # Activate .venv using your platform's normal activation command.
   python -m pip install .

After the ``v0.1.0`` tag is published, install the package from PyPI:

.. code-block:: sh

   python -m pip install openkl

Or install a wheel built and tested for your Python version, OS, and architecture:

.. code-block:: sh

   python -m pip install /path/to/openkl.whl

Basic usage
-----------

.. code-block:: python

   import numpy as np
   import openkl as okl

   values = okl.array(np.arange(4, dtype=np.float32), dtype="float32", device="cpu")
   print((values + values).to_numpy())  # [0. 2. 4. 6.]

   sales = okl.DataFrame({"amount": [2, 5]})
   result = okl.sql("SELECT SUM(amount) AS total FROM sales", sales=sales)
   print(result)

Launch the terminal interface with ``openkl`` in an interactive terminal.
Type ``/settings`` to select a device, input mode, CPU threads, preview size,
and profiling. Existing ``openkl --help`` and other subcommands remain usable
from scripts.

Optional integrations
---------------------

.. code-block:: sh

   python -m pip install "openkl[cloud]"  # PyArrow, Delta Lake, Iceberg
   python -m pip install "openkl[ml]"     # PyTorch/scikit-learn integrations
   python -m pip install "openkl[ray]"    # Ray integration

From a checkout, use ``".[cloud]"`` and so on instead.

Basic imports, CPU arrays, the tested SQL example, and the terminal workspace do
not require those optional packages. Parquet/Arrow and lakehouse paths can
require PyArrow; requesting such an operation without its dependency should
produce installation guidance.

Versions and license
--------------------

Python package version: ``0.1.0``. The independently versioned terminal UI
currently displays ``0.1.0v``. Release tags are checked against the Python
package version, not the terminal's display version.

OpenKL is distributed under the `Apache License 2.0 <https://github.com/Aksel588/openkl/blob/main/LICENSE>`_.
See `NOTICE <https://github.com/Aksel588/openkl/blob/main/NOTICE>`_ for the existing
third-party acknowledgments.
