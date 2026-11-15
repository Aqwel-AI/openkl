OpenKL 0.1.0: first release
===========================

OpenKL 0.1.0 is the first release of an experimental numerical and columnar
analytics library. It includes CPU arrays and DataFrames, SQL, custom data
workflows, an interactive terminal, disk-backed CSV analytics, and selected
Metal, CUDA and HIP paths. See ``support.rst`` for operation-level scope and
recorded validation; available code is not a blanket support guarantee.

CUDA and HIP hardware qualification remains pending. Native Windows builds
are unsupported. GPU requests may fall back to CPU, and strict device execution
is not yet implemented. Research modules have separate qualification needs.

The release pipeline validates source archives and platform wheels before
publishing. A ``v0.1.0`` tag must match the package version. A tag or release
should only be created after the candidate checks pass. Earlier benchmark
records retain their original development version labels and environments.
