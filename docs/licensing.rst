Licensing and dependency inventory
==================================

OpenKL's project license is the Apache License 2.0 in the root ``LICENSE`` file.
The existing ``NOTICE`` file records third-party acknowledgments, including
pybind11, the Apache Arrow C Data interface, and NumPy. Preserve these files in
source distributions and inspect the licenses/notices in each built artifact.

Dependency inventory
--------------------

The declared core Python runtime dependencies are ``numpy`` and
``prompt-toolkit``. Their resolved versions and transitive packages can vary
within the declared constraints. Build dependencies include setuptools, wheel,
pybind11, CMake, and Ninja; native source builds require zlib. Optional extras
include PyArrow, Delta Lake, Iceberg, Ray, PyTorch, and scikit-learn integrations.
LP64 LAPACK/OpenBLAS is an optional native dependency outside macOS; macOS uses
Accelerate. Upstream LAPACK/OpenBLAS BSD notices ship under ``licenses/`` and in
wheel license metadata. Repaired Linux wheels can also bundle compiler runtime
libraries, including libgfortran; inspect their exact notices and runtime
exceptions as part of artifact qualification.

Release automation creates a CycloneDX inventory from a minimal installed Python
environment and attaches the existing native SPDX inventory. The Python report
does not enumerate all OS libraries, GPU drivers/SDKs, compiler runtimes, or
the dependencies of every optional extra. Review those separately for the exact
artifacts and extras being distributed.

Verification scope
------------------

Repository tests verify the presence of license/notices, declared project
metadata, and coverage of direct dependency names in this inventory. They do
not establish licensing compatibility of the complete transitive graph. A
package-name denylist cannot prove that an artifact has no copyleft components.
No complete new third-party license audit is asserted by these tests.
