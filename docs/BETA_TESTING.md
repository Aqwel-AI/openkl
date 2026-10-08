# OpenKL v1.0.0 Release Candidate & Beta Program Guide

**Release Candidate**: `v1.0.0rc1`  
**Target Release**: `v1.0.0`  
**Coordinator**: Aqwel AI Research Group  

---

## 1. Overview & Objective

Welcome to the OpenKL Release Candidate (RC) Beta Program! OpenKL `1.0.0rc1` is the final candidate before the official public release. The objective of this beta phase is to validate installability, hardware accelerator detection, numerical precision, and zero-copy bridges across diverse operating systems and hardware configurations.

---

## 2. Installation Instructions

### Option A: Install from TestPyPI
```bash
pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ openkl==1.0.0rc1
```

### Option B: Install from GitHub Pre-Release Wheel
```bash
pip install https://github.com/AkselAghajanyan/openkl/releases/download/v1.0.0rc1/openkl-1.0.0rc1-py3-none-any.whl
```

### Option C: Build from Source
```bash
git clone https://github.com/AkselAghajanyan/openkl.git
cd openkl
git checkout v1.0.0rc1
pip install -e . --no-build-isolation
```

---

## 3. Quick Verification Smoke Test

Run the following one-liner to verify your backend detection and SIMD capabilities:

```bash
python3 -c "import openkl as okl; print(okl.backend_info()); df = okl.DataFrame({'a': [1, 2, 3], 'b': [4.0, 5.0, 6.0]}); print(df); print('Total:', df['b'].sum())"
```

Expected output:
```text
{'version': '1.0.0rc1', 'backend': 'metal' (or 'cpu'), 'threads': 14, ...}
 Index | a (int64) | b (float64)
-------+-----------+------------
     0 |         1 |           4
     1 |         2 |           5
     2 |         3 |           6
Total: 15.0
```

---

## 4. Beta Testing Validation Matrix

| Test Category | Target Workflow | Verification Command | Expected Result |
| :--- | :--- | :--- | :--- |
| **1. Platform & Backend** | Hardware detection | `openkl info` | Accurately identifies CPU SIMD or Metal/CUDA |
| **2. Embedded SQL** | ANSI SQL query engine | `openkl query data.parquet "SELECT ..."` | Sub-millisecond vector aggregations |
| **3. Interop Bridge** | Arrow C Data Interface | `python -c "import openkl as okl, pyarrow as pa; pa.array(okl.Series([1, 2, 3]))"` | Zero-copy pointer exchange without crash |
| **4. Out-of-Core Spill** | Low memory aggregation | `df.groupby_spill(by='key', agg={'val': 'sum'}, max_in_memory_keys=500)` | Successful spill to NVMe disk |
| **5. Examples Suite** | Real-world scripts | `python examples/01_fintech_tick_analytics.py` | Clean exit with code 0 |

---

## 5. Bug Triage & Fix-Before-Launch Criteria

Beta issues are classified using the following severity tiers:

- **🚨 P0 (Launch Blocker)**:
  - Segmentation fault, abort, or memory corruption.
  - Silent numeric data corruption or precision loss.
  - Failure to install on clean supported OS (macOS Apple Silicon/Intel, Linux x86_64, Windows x64).
  - *SLA*: Fixed within 24 hours prior to `v1.0.0` release.
- **⚠️ P1 (High Priority)**:
  - Severe performance regression (>20% slower than Pandas or baseline).
  - Failure in optional extras imports.
  - *SLA*: Addressed before public LinkedIn/HN announcement.
- **ℹ️ P2 (Low Priority / Post-Launch)**:
  - Minor cosmetic string formatting or non-blocking docstring typos.
  - Scheduled for `v1.0.1` or `v1.1.0`.

---

## 6. How to Submit Feedback

- **GitHub Issue**: Submit using the [Bug Report Form](https://github.com/AkselAghajanyan/openkl/issues/new?template=bug_report.yml) with title prefix `[RC-Beta]`.
- **Email Contact**: `aksel.aghajanyan@aqwel.ai`
