# Security Policy

The OpenKL team takes the security of our data engine, IPC subsystems, memory mappings, and network transports seriously. We appreciate the efforts of security researchers and engineers who responsibly disclose vulnerabilities to us.

---

## Supported Versions

Security updates are prioritized for the latest minor and patch releases:

| Version | Supported          | Security Patches |
| ------- | ------------------ | ---------------- |
| 1.0.x   | :white_check_mark: | Active           |
| < 1.0   | :x:                | End-of-Life      |

---

## Reporting a Vulnerability

**Please do NOT disclose security vulnerabilities publicly via GitHub Issues, Discussions, or social media.**

To report a vulnerability responsibly:

1. **Email Contact**: Send an encrypted or detailed report to [security@aqwel.ai](mailto:security@aqwel.ai) or [aksel.aghajanyan@aqwel.ai](mailto:aksel.aghajanyan@aqwel.ai).
2. **Subject Line**: Use `[SECURITY REPORT] <Short summary of vulnerability>` in your email title.
3. **Report Contents**:
   - Detailed description of the vulnerability.
   - Proof-of-concept (PoC) exploit script or reproducible command sequence.
   - Affected OpenKL version, operating system, and hardware architecture.
   - Any known mitigation or potential fix.
   - Assessment of impact (e.g. Memory corruption, Arbitrary code execution, Privilege escalation, Denial of Service).

---

## Response Timeline & SLA

- **Initial Response**: Within **48 hours**, an engineer will acknowledge receipt of your report.
- **Triage & Reproduction**: Within **5 business days**, we will determine severity and confirm reproduction.
- **Remediation & Patch**: We aim to release a patched version within **14 to 30 days**, coordinated with public disclosure.
- **Public Disclosure**: Coordinated release and CVE assignment will be conducted once patches are available on PyPI and GitHub.

---

## Security Architecture & Best Practices

- **Memory Safety**: OpenKL core parsers and allocators undergo Continuous Fuzzing (libFuzzer/AFL) and AddressSanitizer/UndefinedBehaviorSanitizer test runs in CI.
- **Inter-Process Shared Memory (`openkl.ipc`)**: POSIX shared memory segments and memory-mapped files enforce strict file descriptor permissions (`0600`) restricted to the current user. When sharing across processes, ensure that execution namespaces and user permissions are properly segregated.
- **Flight & Network Endpoints (`openkl.flight`)**: By default, development Flight servers bind to `localhost`. When deploying to production networks, always enable TLS/mTLS encryption and authentication tokens.
- **Experimental Cryptography Disclaimer (`openkl.crypto`)**: While `openkl.crypto` utilizes standard AES-256-GCM primitives, the Homomorphic Column Vector and Differential Privacy modules are research-grade reference implementations and should not be relied upon as certified cryptographic hardware enclaves without independent auditing.
