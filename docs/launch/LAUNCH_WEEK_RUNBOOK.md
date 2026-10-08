# OpenKL Launch-Week Operations & Incident Runbook

**Version**: 1.0.0  
**Target Audience**: OpenKL Core Maintainers & On-Call Release Engineers  
**Scope**: Launch-week triage, issue response SLAs, hotfix protocol, benchmark challenge handling.

---

## 1. Incident Classification & Response SLAs

All incoming GitHub issues, discussions, and Discord/Slack queries during launch week must be triaged according to the following matrix:

| Priority | Criteria | SLA Response | SLA Mitigation / Patch |
| :---: | :--- | :---: | :---: |
| **P0 (Critical)** | Silent data corruption, memory segmentation fault in core operators (`sum`, `filter`, `join`), or fatal install crash blocking all users on a supported tier. | < 1 hour | < 6 hours (hotfix release `v1.0.1`) |
| **P1 (High)** | Platform wheel build failure on specific Python minor versions (e.g., Python 3.10 Linux aarch64), or panic under specific null handling scenarios. | < 4 hours | < 24 hours |
| **P2 (Medium)** | Performance regression reported under non-standard hardware, unexpected CPU fallback, or typing/Mypy edge cases. | < 12 hours | Next patch sprint |
| **P3 (Low)** | Documentation typo, website asset rendering issue, feature request, general design discussion. | < 24 hours | Standard triage |

---

## 2. Hotfix Protocol (`v1.0.x`)

If a P0 or P1 bug is identified post-launch, follow this exact sequence:

1. **Reproduction in Sandbox**:
   - Create minimal standalone reproduction under `tests/python/test_repro_p0_<issue>.py`.
   - Verify failure against current `v1.0.0` tag.
2. **Branching**:
   ```bash
   git checkout -b hotfix/v1.0.1 v1.0.0
   ```
3. **Patch Application**:
   - Apply minimal surgical fix in `src/` (C++) or `python/openkl/` (Python).
   - Bump version to `1.0.1` in `pyproject.toml` and `python/openkl/__init__.py`.
4. **Verification Gates**:
   ```bash
   ./build/openkl_cpp_tests
   PYTHONPATH=python /opt/anaconda3/bin/python3.12 -m pytest tests/python -q -p no:cacheprovider
   ./scripts/verify_clean_install.sh
   ```
5. **Tag & Release**:
   ```bash
   git commit -am "chore: release v1.0.1 hotfix for issue #xxx"
   git tag -a v1.0.1 -m "OpenKL v1.0.1 hotfix"
   git push origin hotfix/v1.0.1 --tags
   ```
   GitHub Actions `.github/workflows/release.yml` will automatically build binary wheels and publish to PyPI via OIDC.

---

## 3. Protocol for Benchmark Challenges & Discrepancy Claims

Post-launch, community members may challenge performance benchmarks or report that alternative engines run faster on their specific machines. Follow this protocol:

1. **Standard Hardware Request**:
   - Request full hardware profile: CPU model, RAM speed, OS version, GPU model, Python version.
   - Run diagnostic: `python3 -c "import openkl as okl; print(okl.backend_info())"` to verify whether hardware acceleration was active or running in CPU fallback mode.
2. **Reproducibility Script**:
   - Point the user to [`paper/reproduce_benchmarks.py`](../../paper/reproduce_benchmarks.py).
   - Ensure the benchmark accounts for warm-up iterations (JIT and memory mapping overheads) and identical data generation seeds.
3. **Fair Comparison Guidelines**:
   - Verify that all engines are executing on the same thread count (`okl.config.set_threads(N)` vs `POLARS_MAX_THREADS=N` vs DuckDB `threads=N`).
   - Confirm identical data types (e.g. 64-bit float vs 32-bit float).
   - Check if comparisons involve cold disk I/O vs in-memory compute kernels.

---

## 4. Launch-Week Frequently Asked Questions (FAQ)

### Q: Does OpenKL work on Windows?
**A**: Yes! OpenKL installs on Windows via CPU SIMD fallback. Native GPU acceleration currently targets Apple Silicon (Metal) and Linux/NVIDIA (CUDA). Native Windows DirectX 12 / DirectCompute GPU support is scheduled for v1.1.0 (see [docs/ROADMAP_V1_1.md](../ROADMAP_V1_1.md)).

### Q: How does OpenKL compare to Polars and DuckDB?
**A**: Polars and DuckDB are world-class columnar systems. OpenKL's unique design focuses on:
- Native Apple Silicon Metal GPU shaders with zero-copy Unified Memory.
- Ultra-low latency microsecond Arrow C Data pointer exchange with zero serialization.
- Built-in out-of-core NVMe spill engine and Incremental Materialized Views (IVM).

### Q: Can OpenKL be deployed in AWS Lambda or GCP Cloud Run?
**A**: Yes. OpenKL compiles to self-contained wheels with zero external C++ dependencies and operates with small memory footprints, making it ideal for containerized serverless tasks.

### Q: Is there any data telemetry or phone-home tracking?
**A**: No. OpenKL contains zero telemetry, zero network tracking, and operates 100% offline. See [`docs/PRIVACY_AND_TELEMETRY.md`](../PRIVACY_AND_TELEMETRY.md).
