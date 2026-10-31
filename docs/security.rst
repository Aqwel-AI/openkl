Security boundaries and reporting
=================================

Threat Model
------------

OpenKL executes native code in the user's Python process. Its terminal worker
is a separate local process for responsiveness and cancellation; it is not a
filesystem/network security sandbox. Python entered in the terminal has the
user's normal permissions. Treat imported files, queries, code, native modules,
and optional services according to their own trust boundaries.

Current implementation defaults
--------------------------------

* POSIX shared-memory creation uses mode ``0600`` and rejects directory-traversal
  names in the tested IPC interface. This does not isolate processes belonging
  to the same user or a privileged administrator.
* The tested Python Flight SQL service defaults to ``127.0.0.1`` and supports an
  authentication-token parameter. A localhost default does not qualify a
  publicly exposed deployment or every serving module.
* CMake supports ``OPENKL_ENABLE_ASAN`` for address/undefined-behavior checking.
  A passing smoke or normal test run is not evidence that the full library has
  passed a sanitizer or external security audit.

Research cryptography
----------------------

Homomorphic computation modules are research-grade implementations. The project
does not claim independent cryptographic certification or production security
qualification from its numerical tests. This also applies to custom privacy
and encryption functionality unless a specific audited scope is documented.

Reporting
---------

The project's existing security-report address is ``security@aqwel.ai``.
Include affected version/commit, platform, a minimal reproducer, and impact.
Avoid posting sensitive exploit details, credentials, or private datasets in a
public bug report. This document makes no unverified response-time SLA or claim
that a formal third-party security audit is complete.
