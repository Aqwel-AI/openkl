# Security policy

## Reporting a vulnerability

Email **security@aqwel.ai**. Please do not open a public GitHub issue for security problems.

Include:

- the affected version (`openkl version`) or commit;
- your platform;
- a minimal reproducer;
- the impact you observed.

Leave out credentials, private datasets and full exploit details that are not needed to understand the problem.

## Supported versions

| Version | Supported |
| --- | --- |
| 0.1.x | Yes |

## Scope

OpenKL runs native code inside your Python process. The `openkl` terminal runs your code in a local worker process with your normal permissions; it is **not a sandbox**. Research modules, including the homomorphic-encryption code, have no independent security audit. The full threat model and current defaults are in [docs/security.rst](docs/security.rst).

The project does not promise a response time and has not completed a third-party security audit.
