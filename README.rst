OpenKL
======

OpenKL is an experimental numerical and columnar analytics library with a C++17
core, Python arrays/DataFrames, SQL, and an interactive terminal workspace.
CPU execution is the baseline; selected operations also have Metal, CUDA, and
experimental HIP implementations. Backend availability is not a guarantee that
every operation executes on that backend.

Start here
----------

* `Project README and usage guide <https://github.com/Aqwel-AI/openkl/blob/main/README.md>`_
* `Getting started <https://github.com/Aqwel-AI/openkl/blob/main/docs/getting_started.rst>`_
* `File workflows <https://github.com/Aqwel-AI/openkl/blob/main/docs/file_workflows.rst>`_
* `API stability and support policy <https://github.com/Aqwel-AI/openkl/blob/main/docs/API_STABILITY.rst>`_
* `Execution reports, strict devices and disk batches <https://github.com/Aqwel-AI/openkl/blob/main/docs/execution.rst>`_
* `Operation and backend capabilities <https://github.com/Aqwel-AI/openkl/blob/main/docs/CAPABILITIES.rst>`_
* `Release notes <https://github.com/Aqwel-AI/openkl/blob/main/CHANGELOG.md>`_
* `Security policy <https://github.com/Aqwel-AI/openkl/blob/main/SECURITY.md>`_
* `Contributing <https://github.com/Aqwel-AI/openkl/blob/main/CONTRIBUTING.md>`_

OpenKL 0.1.0 is alpha software. CPU execution is the baseline. CUDA and HIP
have not yet been qualified on hardware; native Windows is not supported.
Research modules are experimental and are not part of the qualified scope.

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

Once the package is published to PyPI, install it with:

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

For a DataFrame filter-and-group example, source installation details, and
troubleshooting, see the `Getting started guide
<https://github.com/Aqwel-AI/openkl/blob/main/docs/getting_started.rst>`_.
OpenKL is alpha software; read the `API stability policy
<https://github.com/Aqwel-AI/openkl/blob/main/docs/API_STABILITY.rst>`_ before
building a dependency on its public API.

Launch the terminal interface with ``openkl`` in an interactive terminal.
Type ``/settings`` to select a device, input mode, CPU threads, preview size,
and profiling. Existing ``openkl --help`` and other subcommands remain usable
from scripts.

Optional integrations
----------------------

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

OpenKL is distributed under the `Apache License 2.0 <https://github.com/Aqwel-AI/openkl/blob/main/LICENSE>`_.
See `NOTICE <https://github.com/Aqwel-AI/openkl/blob/main/NOTICE>`_ for the existing
third-party acknowledgments.
