Repository files and .gitignore
===============================

This page explains what the public repository contains, what ``.gitignore``
keeps out, and why. If a file you expect is missing from a fresh clone, check
here first.

What the repository contains
----------------------------

=================================  ===============================================
Path                               Contents
=================================  ===============================================
``src/``, ``include/``             C++ core, GPU backends (Metal, CUDA, HIP)
``python/openkl/``                 Python package
``python/bindings.cpp``            pybind11 bindings for the native core
``tests/``                         Python (``tests/python``) and C++ (``tests/cpp``)
                                   test suites, plus packaging checks
``benchmarks/``                    Benchmark scripts and the published workflow
                                   results in ``benchmarks/results/custom_workflows/``
``examples/``                      Runnable examples, notebooks and small sample data
``docs/``                          Documentation (this folder)
``scripts/``                       Release, qualification and validation scripts
``assets/``, ``docs/assets/``      Logo, banner, diagrams and the demo animation
``.github/``                       CI workflows and issue templates
``CONTRIBUTING.md``                How to build, test and send changes
``SECURITY.md``                    How to report a vulnerability
``CHANGELOG.md``                   Changes in each release
=================================  ===============================================

What .gitignore keeps out
-------------------------

Each group below matches a section of ``.gitignore``.

Operating system and editor files
  ``.DS_Store``, ``Thumbs.db``, ``.idea/``, ``.vscode/``, editor swap files.
  These are personal to each machine.

Native build output
  ``build/``, ``build-*/``, ``build_*/`` (CI uses ``build-gpu`` and
  ``build_asan``), ``cmake-build-*/`` (CLion), object files and static
  libraries, and compiled extensions (``*.so``, ``*.dylib``, ``*.dll``,
  ``*.pyd``). Everything here is rebuilt from source with
  ``python -m pip install .`` or CMake; committing it would tie the repository
  to one platform and Python version.

Python build output and caches
  ``__pycache__/``, ``*.egg-info/``, ``dist/``, ``wheelhouse/`` (cibuildwheel
  output) and virtual environments. Release wheels are published to PyPI, not
  stored in git.

Test, coverage and tool caches
  ``.pytest_cache/``, ``.hypothesis/``, coverage files, ``htmlcov/``,
  ``.mypy_cache/``, ``.ruff_cache/`` and notebook checkpoints. They are
  recreated on every run.

Local data and generated outputs
  Large ``data/*.csv`` and ``data/*.parquet`` files, which the benchmark
  scripts download or generate; ``*.sqlite`` databases created with
  ``DiskDataset``; and local benchmark runs such as
  ``benchmarks/results/*_smoke/``. The published workflow measurements in
  ``benchmarks/results/custom_workflows/`` are tracked.

Maintainer-only material
  ``paper/`` (research manuscripts and promotional images), ``scratch/``
  (throwaway experiments), ``markdown/`` (local notes), ``ROADMAP.md`` (the
  maintainers' version plan, kept private), LaTeX build files, and
  ``openkl.aqwelai.xyz/`` (the project website, maintained separately;
  ``scripts/generate_launch_assets.py`` may write into it locally). These were
  removed from the repository on 2026-11-15 because they are not part of the
  library. Earlier versions remain in git history.

Secrets
  ``.env`` files and key or certificate files (``*.pem``, ``*.key``,
  ``*.p12``). Never commit credentials. If one is committed by mistake,
  removing the file is not enough: rotate the credential, because it remains
  in git history.

Removed on 2026-11-15
---------------------

The following were deleted from the repository because users do not need
them. They remain recoverable from git history.

* ``paper/``: research manuscripts with outdated version claims, and LinkedIn
  images.
* ``scratch/``: experimental benchmark scripts.
* ``docs/openkl_v3_technical_report.pdf`` and
  ``docs/openkl_benchmark_report.pdf``/``.tex``: reports for earlier version
  numbers.
* ``docs/release_3_1_0.rst`` and ``docs/release_3_2_0.rst``: release notes
  from before the project was renumbered to 0.1.0.
* ``docs/performance_optimization_plan.rst`` and
  ``docs/workflow_expansion_plan.rst``: internal plans, replaced by
  ``improvement_plan.rst``.
* ``benchmarks/results/custom_workflows_320/`` and
  ``benchmarks/results/custom_workflows_smoke/``: superseded results.
* Unused images in ``assets/``: three LinkedIn charts whose numbers contradict
  the measured benchmarks, and an ASCII banner with an outdated tagline. The
  remaining launch images were regenerated from measured data.
* The ``openkl paper`` command, which only served the ``paper/`` folder.

Benchmark results also no longer record absolute local paths; the script
stores only file names for the Python executable and the native extension.

Checking before you commit
--------------------------

.. code-block:: sh

   git status --short                  # what will be committed
   git check-ignore -v <path>          # which rule ignores a path
   git ls-files -ci --exclude-standard # tracked files that an ignore rule matches

The last command should print nothing. A tracked file that matches a rule
stays tracked; remove it with ``git rm --cached <path>`` if it should not be
published.
