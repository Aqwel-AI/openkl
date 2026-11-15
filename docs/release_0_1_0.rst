OpenKL 0.1.0: first release
===========================

OpenKL 0.1.0 is the first release of an experimental numerical and columnar
analytics library. It includes CPU arrays and DataFrames, SQL, custom data
workflows, an interactive terminal, disk-backed CSV analytics, and selected
Metal, CUDA and HIP paths. See ``support.rst`` for operation-level scope and
recorded validation; available code is not a blanket support guarantee.

Highlights
----------

Measured on an Apple M4 Pro with ten million rows; the README has the full
table, including where Polars is faster.

* ``read_csv`` infers int64, float64 or text per column like pandas, follows
  RFC 4180 quoting, parses floats bit-exactly and reads in parallel: 0.09 s for
  252 MB (pandas 0.70 s).
* Sorting uses a stable radix sort: 0.18 s (pandas 1.14 s). NaN sorts last.
* Groupby, filter and join use typed and parallel paths: 0.029 s, 0.008 s and
  0.057 s (pandas 0.098 s, 0.036 s and 0.156 s). Joins return rows in the same
  order as pandas, including duplicate keys.
* ``okl.sql`` runs common single-table queries natively (0.04 s for a grouped
  sum) and falls back to SQLite for everything else.
* The custom workflows ``profile_data``, ``parse_numeric``, ``checked_merge``
  and ``compare_rows`` are faster than equivalent pandas code from 10,000 to
  1,000,000 rows.

Fixed before release
--------------------

* ``read_csv`` previously parsed every column as float32, which changed large
  integers (``123456789`` became ``123456792``), rounded decimals and turned
  text into ``0.0``. The terminal's ``/load`` and ``openkl inspect``/``query``
  used the same reader.
* Groupby aggregates did not skip missing values: one NaN made a group's sum
  or mean NaN, and ``count`` included missing rows. They now follow pandas.
* Sorting a column containing NaN was undefined behaviour.
* The workflow benchmark script did not run, and two release checks expected
  old version numbers. CI now runs the examples, the release health check and a
  benchmark smoke test.
* Documentation, CLI text and launch images no longer claim features or speeds
  that were not measured.

Known limitations
-----------------

* Data larger than RAM needs the explicit ``DiskDataset`` path; ``LazyFrame``
  and native external operators still materialize their inputs.
* SQL joins, ``HAVING`` and expressions run through SQLite and are much slower
  than the native path.

CUDA and HIP hardware qualification remains pending. Native Windows builds
are unsupported. GPU requests may fall back to CPU, and strict device execution
is not yet implemented. Research modules have separate qualification needs.

The release pipeline validates source archives and platform wheels before
publishing. A ``v0.1.0`` tag must match the package version. A tag or release
should only be created after the candidate checks pass. Earlier benchmark
records retain their original development version labels and environments.
