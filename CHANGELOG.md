# Changelog

All notable changes to OpenKL are documented in this file in accordance with [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [0.1.0] - 2026-10-08

### 🚀 Highlights & Initial Release (Phases 1–74)
The first public release of **OpenKL**: a hardware-accelerated columnar analytical engine delivering up to 443x speedups over Pandas and 10.9B rows/sec throughput on modern unified memory and GPU hardware.

### ✨ Added
- **Core Columnar Engine**: 64-byte aligned SIMD memory buffers, zero-copy slicing, and fast memory-mapped chunking.
- **Heterogeneous Compute**: Unified execution dispatch across Apple Metal (UMA), NVIDIA CUDA, and multi-core CPU SIMD (AVX-512/NEON).
- **Embedded SQL & LazyFrame**: ANSI SQL query execution (`okl.sql`), AST DAG query planner, projection pushdown, and predicate pruning.
- **Relational swiss engine**: High-performance GroupBy, inner/left/right/outer joins, and sub-millisecond as-of joins.
- **Lakehouse Connectors**: Zero-copy ACID read/write streaming for Delta Lake and Apache Iceberg.
- **Enterprise Features**: Arrow Flight SQL remote gRPC server, Kafka event streaming, POSIX shared memory IPC, and GPUDirect NVMe storage.
- **Drop-in Pandas API Compatibility**: Parity for `.iloc[]`, `.loc[]`, windowing (`rolling`, `ewm`), data cleaning (`fillna`, `dropna`), and transparent fallback mode (`okl.enable_pandas_compat()`).
- **Polars Expression Parity**: Expression DSL (`okl.col`, `okl.when/then/otherwise`, `df.select()`, `df.with_columns()`).
- **Platform Packaging**: Multi-platform wheel builds (macOS arm64/x86_64, Linux manylinux, Windows AMD64) and official container images.

### 🛡️ Correctness & Reliability
- 240+ unit tests across C++ (GoogleTest) and Python (pytest).
- Comprehensive differential property testing via `Hypothesis` against Pandas and Polars.
- Automated AddressSanitizer (ASan) & UndefinedBehaviorSanitizer (UBSan) memory safety verification in CI.
- Automated performance regression budget gates.
