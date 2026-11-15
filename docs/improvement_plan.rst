Improvement plan
================

Review date: 2026-11-15. This list turns the project review into work items.
It complements ``project_roadmap.rst`` (contract, hardware qualification and
maintainability) and ``out_of_core_architecture.rst`` (larger-than-RAM data).
Each item states why it matters. Items marked [x] were done on 2026-11-15;
evidence is in the commit, the tests named, and the benchmark files.

1. Correctness and trust
------------------------

* [x] **read_csv corrupted data.** Every column was parsed as float32:
  ``123456789`` became ``123456792``, ``19.99`` became ``19.989999771`` and
  text became ``0.0``. It now infers int64, float64 or text like pandas,
  follows RFC 4180 quoting, and parses floats bit-exactly. Tests:
  ``tests/python/test_fast_paths.py`` (``read_csv``), ``tests/cpp/test_main.cpp``
  section 12.
* [x] **Join row order** for duplicate right keys was the reverse of pandas.
  Joins now match pandas row for row.
* [x] **Sorting with NaN** was undefined behaviour (an invalid comparator). NaN
  now sorts last, as in pandas.
* [x] **Groupby with missing values**: one NaN made the whole group's sum or
  mean NaN, and ``count`` included missing rows. Aggregates now skip missing
  values like pandas. Test: ``test_groupby_aggregates_skip_missing_like_pandas``.
* [x] **The workflow benchmark script never ran**: about 30 calls had lost
  their parentheses, so it timed nothing. It has been repaired and now runs in
  CI.
* [x] Two release checks hard-coded old version numbers (a test expecting
  version >= 2.0.0 and ``scripts/rc_health_check.py`` expecting 1.0.0). Both
  now compare against ``pyproject.toml``.
* [x] Docstrings that promised more than the code does were corrected:
  ``groupby_spill`` ("billions of keys", NVMe), ``LazyFrame.collect`` ("fused
  kernels"), "zero-copy" SQL and reshaping, and the vector search speed claim.
* [ ] Audit the remaining public docstrings and module names the same way,
  especially "zero-copy" interop claims and the research modules. A visitor
  who finds one overstated claim stops trusting the rest.
* [ ] Expand differential tests against pandas for nulls, empty inputs,
  integer boundaries, joins and groups (roadmap phase 3). Document every
  intentional difference.

2. Focus and scope (needs a maintainer decision)
------------------------------------------------

* [ ] **Choose the core and move the rest out.** The repository mixes a
  dataframe/SQL library with LLM serving, RLHF, diffusion, Mamba,
  quantization, vector search, edge export, crypto and geo modules (26 Python
  subpackages, a 6,300-line ``bindings.cpp``). Contributors cannot find the
  core, and the project cannot test all of it. Proposal: keep arrays,
  DataFrame, SQL, I/O, devices, custom workflows and the terminal; move the
  research modules to a separate ``openkl-labs`` package or repository.
* [ ] **State the goal in one sentence** at the top of the README, for example
  "one dataframe and SQL API across Apple, NVIDIA and AMD GPUs, with CPU as
  the fallback". Today the README says this, but the repository contents say
  something broader.
* [x] Removed material that does not belong in a library repository: the
  ``paper/`` folder (manuscripts, LinkedIn images), ``scratch/``, generated
  PDF reports, pre-0.1.0 release notes, internal plan documents and old
  benchmark result folders, plus the ``openkl paper`` command that served them.
  Local paths are no longer recorded in benchmark results.

3. Performance
--------------

Done (10 million rows, Apple M4 Pro; see the README table):

* [x] Sort: stable radix argsort, 2.03 s to 0.18 s (pandas 1.14 s).
* [x] Groupby: dense integer and string key paths, 0.077 s to 0.029 s.
* [x] ``okl.sql``: native single-table execution, 5.47 s to 0.04 s for a
  grouped sum, with automatic fallback to SQLite for anything else.
* [x] Filter: branchless, parallel index extraction and row-parallel gather,
  29 ms to 8 ms (Polars 7 ms).
* [x] Join: parallel probe and gather, 132 ms to 57 ms (Polars 23 ms).
* [x] read_csv: parallel, typed parser, 0.5 s (with corrupted output) to
  0.09 s (pandas 0.70 s, Polars 0.03 s).
* [x] Custom workflows ``profile_data``, ``parse_numeric``, ``checked_merge``
  and ``compare_rows`` are faster than pandas from 10k to 1M rows.

Next, to close the gap with Polars:

* [ ] **One shared thread pool.** Each parallel operator currently starts its
  own ``std::async`` tasks. A pool removes thread start-up cost and
  oversubscription, and allows a user setting such as ``okl.config.threads``.
* [ ] Sort: parallel radix passes (Polars is 1.7x faster).
* [ ] Join: partitioned parallel build, string-key fast path (Polars is 2.5x
  faster).
* [ ] read_csv: build string columns from offsets instead of one
  ``std::string`` per value; parallel final concatenation (Polars is 3.2x
  faster).
* [ ] String filter and take paths copy each value into ``std::string``.
* [ ] Multi-column groupby and aggregation: run on all cores.
* [ ] SQL: execute joins, ``HAVING`` and expressions natively, so SQLite
  leaves the hot path entirely.

4. Larger-than-RAM data
-----------------------

* [ ] Build the streaming engine in ``out_of_core_architecture.rst``, phases
  1 to 5. Until then the claim "solves pandas' big-data problem" does not
  hold for the main API; only ``DiskDataset`` (SQLite) is memory-bounded.

5. GPU: the differentiator
--------------------------

* [ ] Qualify CUDA and HIP on real hardware (roadmap phase 2).
* [ ] Publish GPU benchmarks (Metal, CUDA, HIP) against CPU OpenKL, Polars and
  cuDF where available. Multi-vendor GPU execution is the reason to choose
  OpenKL over Polars, so it should lead the README once qualified.

6. Releases and community
-------------------------

* [x] CI now runs the examples, the release health check and a benchmark
  smoke run, so a broken script fails CI.
* [x] Regression tests for every fast path (``tests/python/test_fast_paths.py``,
  69 tests) and a reproducible comparison benchmark
  (``benchmarks/bench_vs_libraries.py``).
* [ ] Publish wheels to PyPI for the ``v0.1.0`` tag.
* [x] Added ``CONTRIBUTING.md``, ``SECURITY.md`` and ``CHANGELOG.md`` at the
  repository root, where GitHub links them.
* [ ] Open labelled "good first issue" tickets, for example items in section 3.
* [ ] Add a pull-request template and a code of conduct (issue templates
  exist).
* [ ] Split ``python/bindings.cpp`` by domain (roadmap phase 5).
* [ ] Support native Windows or keep stating clearly that WSL2 is required.
