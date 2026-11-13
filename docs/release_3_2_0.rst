OpenKL 3.2.0 release notes
==========================

This release keeps the 3.1.0 workflow results and speeds up the CPU paths that
were spending their time rebuilding Python lists. It does not claim complete
pandas/NumPy parity, universal performance superiority, or qualification for
every accelerator. Native Windows remains unsupported.

Faster custom workflows
-----------------------

* Scalar checks read dtype metadata. Numeric and gather paths no longer
  materialize a Python list only to discard it.
* ``profile_data`` uses a native exact summary for the common numeric, string,
  and categorical types. Distinct counts are exact and can use memory
  proportional to the number of distinct values.
* ``compare_rows`` and ``checked_merge`` share a typed key index and build
  Python records for differences and unmatched rows.
* ``parse_numeric`` parses ASCII text in a locale-independent native parser.
  Unicode whitespace and non-ASCII separators still parse, including through
  the Python fallback. ``errors="raise"`` still stops at the first invalid row.
* Fitted pipeline transforms validate the schema once, copy the frame once,
  and replace changed columns in that private copy. Input frames stay isolated.
  The parser and column summary release the GIL. No threaded scan and no
  reduced-audit mode were added.

Measured on this machine
------------------------

The 2026-11-13 rerun used Python 3.10.11, NumPy 2.1.2, pandas 2.2.3, a Release
build, and an Apple M4 Pro. Seed 2026, one warmup, five repetitions. At 10000
rows the medians were:

* ``profile_data`` 2.419 ms, pandas 2.559 ms
* ``parse_numeric`` 3.772 ms, pandas 7.247 ms
* ``checked_merge`` 6.104 ms, pandas 2.128 ms
* ``compare_rows`` 3.323 ms, pandas 3.284 ms
* five-step pipeline transform 25.624 ms

The first 10000-row gates were met for profiling, numeric parsing, and row
comparison. The checked join and the pipeline transform missed their first
gates. Stretch goals were not met. These figures are not paired with the
earlier Python 3.12 baseline. Details and the 1000/100000-row runs are in
``workflow_benchmarks.rst``.

Packaging
---------

The Python package version is 3.2.0. Wheels are published by
``.github/workflows/release.yml`` when the ``v3.2.0`` tag is pushed and the
PyPI trusted publisher is configured for owner ``Aksel588``, repository
``OpenKL``, workflow ``release.yml``, and environment ``pypi``.
