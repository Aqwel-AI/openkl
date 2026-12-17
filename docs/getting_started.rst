Getting started with OpenKL
===========================

This guide covers the supported CPU workflow: create or read a DataFrame,
filter rows, group values, and inspect the result. OpenKL 0.1 is alpha; read
the `API stability policy <API_STABILITY.rst>`_ before depending on an API in
production.

Installation
------------

OpenKL requires Python 3.10 or newer. The 0.1.0 release is not yet marked as
released in the repository changelog. When a release is available on PyPI,
install it in a virtual environment with:

.. code-block:: sh

   python -m venv .venv
   # macOS/Linux:
   source .venv/bin/activate
   python -m pip install openkl

Until then, install from a checkout. Source installation builds the native
extension and needs a C++17 compiler. See the repository README for the
macOS and Linux build prerequisites.

.. code-block:: sh

   git clone https://github.com/Aqwel-AI/openkl.git
   cd openkl
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install .

For development, install the ``dev`` extra with
``python -m pip install -e ".[dev]"``. It adds pytest, Hypothesis, pandas, and
mypy for tests, migration comparisons, and the documented core typing check.
These tools are not required for the basic CPU DataFrame example below.

Filter and group a DataFrame
----------------------------

.. code-block:: python

   import openkl as okl

   orders = okl.DataFrame({
       "customer": ["A", "A", "B", "B"],
       "status": ["paid", "paid", "open", "paid"],
       "amount": [12.5, 7.5, 80.0, 10.0],
   })

   paid = orders[orders["status"] == "paid"]
   totals = paid.groupby("customer").agg({"amount": "sum"})
   print(totals)

The `DataFrame API reference <https://github.com/Aqwel-AI/openkl/blob/main/README.md#usage>`_
has a CSV, join, and SQL example. For a file, replace construction with
``orders = okl.read_csv("orders.csv")``. Check inferred types with
``orders.dtypes`` and examine the backend with ``okl.backend_info()``.

Choose a device explicitly when comparing results or performance:

.. code-block:: python

   with okl.device("cpu"):
       totals = paid.groupby("customer").agg({"amount": "sum"})

The CPU path is the qualified baseline on macOS and Linux. Other backends
support selected kernels; unsupported operations may run on the CPU. See the
README's Devices and Limitations sections for the current hardware status.

Optional integrations
---------------------

Install extras only when using those integrations:

.. code-block:: sh

   python -m pip install "openkl[cloud]"  # Arrow, Delta Lake, Iceberg
   python -m pip install "openkl[ml]"     # PyTorch, scikit-learn
   python -m pip install "openkl[ray]"    # Ray

Troubleshooting
---------------

* Run ``openkl doctor`` to inspect the environment and build capabilities.
* Run ``openkl info`` to inspect hardware and backend availability.
* Include ``openkl version``, OS, Python version, and a small reproducer when
  reporting an issue.
* See the `support matrix <API_STABILITY.rst#tested-platforms>`_ for tested
  Python and platform combinations.

For query reports, strict device contexts, disk-backed lazy joins and an
exportable revenue audit, see the `execution guide <execution.rst>`_ and
`capability matrix <CAPABILITIES.rst>`_.
