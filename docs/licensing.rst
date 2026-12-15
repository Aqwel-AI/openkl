Licensing
=========

OpenKL is distributed under the Apache License 2.0. See the repository's
LICENSE and NOTICE files for the license text and third-party attributions.

Dependency inventory
--------------------

The Python package declares NumPy and prompt-toolkit as direct runtime
dependencies. The native extension uses pybind11 at build time. Optional
integrations include Apache Arrow via PyArrow, Delta Lake via deltalake,
and Apache Iceberg via pyiceberg. See the dependency groups in
``pyproject.toml`` and the bundled notices in ``licenses/``.

This inventory covers named direct components. Consult the metadata and
notices for the actual build and environment to identify transitive
dependencies and the licenses that accompany them.
