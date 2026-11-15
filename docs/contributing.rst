Contributing and release checks
================================

Use a branch and describe the concrete behavior changed, a minimal reproduction,
and relevant verification. Preserve existing user data and local changes.
Changes to arithmetic, null handling, or dtype promotion need an independent
reference result and a regression test.

Build and verify
----------------

.. code-block:: sh

   python -m pip install .
   python -m pip install pytest
   python -m pytest tests/packaging -q
   python scripts/verify_clean_install.py

The clean-install harness builds an archive/wheel in temporary storage, installs
it into a disposable environment, and tests outside the checkout. It downloads
build/runtime dependencies and requires an OS compiler for source artifacts.
Use ``--artifact /path/to/package.whl`` or ``--artifact /path/to/package.tar.gz``
to verify an existing artifact.

Native checks
-------------

.. code-block:: sh

   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build --parallel 4
   ctest --test-dir build --output-on-failure
   ./build/openkl_backend_parity cpu --require
   ./build/openkl_backend_parity metal --require

Use the matching Python interpreter when configuring CMake. Optional GPU cases
skip when unavailable; ``--require`` must fail instead of silently passing a
missing backend. Sanitizer builds are configured with ``OPENKL_ENABLE_ASAN=ON``.

The broader Python suite is ``python -m pytest tests/python tests/packaging``.
It includes optional integrations, platform/hardware-dependent tests, and
experimental modules. Record skips, crashes, and failures explicitly. A
source-checkout test run does not replace installed-wheel verification.

Release workflow
----------------

The release validation workflow checks package/runtime versions, builds source
and native wheels, smoke-tests installations, checks metadata, and generates
installed-environment inventory evidence. Manual workflow dispatch does not
publish. Version-tag publishing requires successful dependencies plus configured
GitHub/PyPI trusted publishing for the ``pypi`` environment. The publisher
that matches this repository is owner ``Aksel588``, repository ``OpenKL``,
workflow file ``release.yml``, and environment ``pypi``. Do not add a second
publishing workflow.

Public package tags match the Python package version. The UI display version is
independent. Do not push a tag merely to test the workflow. Windows and each
OS/architecture/Python target require actual runner results; simulated filename
tests or GPU compiler checks are insufficient qualifications.

Files that stay out of git
--------------------------

Build output, caches, local data, maintainer-only material and secrets are
ignored. ``repository_files.rst`` lists each ``.gitignore`` group and why it
exists. Before committing, ``git ls-files -ci --exclude-standard`` should print
nothing.
