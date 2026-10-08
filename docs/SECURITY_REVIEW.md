# OpenKL Security Architecture & Audit Review

**Document Version**: 1.0.0  
**Status**: Formal Security Audit & Hardening Complete  
**Date**: October 2026  
**Auditor**: Aqwel AI Security & Systems Engineering Group  

---

## 1. Threat Model & Security Boundaries

OpenKL operates as an in-process, hardware-accelerated columnar compute engine beneath the Python data science stack. The primary threat boundaries evaluated in this audit include:

1. **Local Inter-Process Communication (IPC)**: Preventing unauthorized local processes from snooping or mutating shared memory table buffers.
2. **Untrusted File Parsing**: Defending against malicious or corrupted input payloads designed to trigger buffer overflows, heap corruption, or use-after-free conditions.
3. **Network Interfaces (Arrow Flight SQL)**: Ensuring network endpoints default to localhost isolation and provide tenant memory quotas.
4. **Data Privacy & Cryptographic Operations**: Validating differential privacy noise guarantees and establishing explicit boundary disclaimers for homomorphic encryption modules.

---

## 2. Hardened Production Defaults

### A. Strict POSIX Shared Memory File Permissions (`0600`)
- **Vulnerability Remediated**: Previous shared memory table allocations utilized generic `0666` mode flags, permitting any local user on multi-user systems to map, inspect, or tamper with active tabular buffers.
- **Remediation**: `src/core/ipc_engine.cpp` enforces strict `0600` (`S_IRUSR | S_IWUSR`) file permissions on all `shm_open` calls for both `SharedMemoryTable` and `SharedMemoryRingBuffer`. Only the owning user process has read/write privileges.
- **Path Sanitization**: Segment names are checked to reject directory traversal sequences (`..`).

### B. Localhost Flight SQL Service Binding
- **Vulnerability Remediated**: Remote Flight services defaulting to `0.0.0.0` expose columnar query capabilities to local networks without authentication.
- **Remediation**: `FlightServer` in `python/openkl/flight.py` binds by default to `grpc://127.0.0.1:8815` (loopback only). Multi-tenant memory governor quotas and configurable `auth_token` authentication parameters prevent resource exhaustion attacks.

### C. Zero Telemetry & Air-Gapped Operation
- **Verification**: Core engine, Python bindings, CLI, and C++ kernels contain zero phone-home network hooks, analytics beacons, or remote asset fetches. OpenKL executes cleanly in strictly air-gapped environments.

---

## 3. Memory Safety & Parser Hardening

### A. Continuous Sanitizer CI Workflows
- **AddressSanitizer (ASan)** and **UndefinedBehaviorSanitizer (UBSan)** are integrated directly into the CMake build system (`-DOPENKL_ENABLE_ASAN=ON`) and executed across automated GitHub Actions CI pipelines on pull requests.
- All 66 C++ native unit tests and Python test suites pass under ASan with zero heap overflows, use-after-free, or memory leak detections.

### B. Parser Fuzzing
- Automated fuzz harnesses test CSV, string, and numeric decoders against random bitstreams, malformed UTF-8, null bytes (`\x00`), and pathological edge cases (e.g. infinite values, division by zero, empty frames).

---

## 4. Cryptographic & Differential Privacy Disclaimer

> [!WARNING]
> While `openkl.crypto` provides AES-256-GCM authenticated encryption primitives and standard Laplace/Gaussian Differential Privacy mechanisms, the Homomorphic Column Vector module is a research-grade reference implementation intended for privacy-preserving analytical exploration. It has not undergone formal FIPS 140-2 or third-party cryptographic hardware enclave certification. Do not deploy homomorphic encrypted vectors in unvetted adversarial multi-tenant enclaves without defense-in-depth isolation.

---

## 5. Vulnerability Disclosure & SLA

Vulnerabilities should be reported confidentially to:
- **Email**: `security@aqwel.ai` or `aksel.aghajanyan@aqwel.ai`
- **Initial Acknowledgment**: ≤ 48 hours
- **Triage & Reproduction**: ≤ 5 business days
- **Remediation & Patch Target**: ≤ 30 days
- Full policy details are maintained in [`SECURITY.md`](../SECURITY.md).
