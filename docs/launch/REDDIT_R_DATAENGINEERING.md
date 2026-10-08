# [r/dataengineering] OpenKL: A C++20 columnar Lakehouse engine with Arrow Flight SQL, Iceberg/Delta, and out-of-core NVMe spill

**Title**: OpenKL v1.0.0: High-performance columnar engine with Arrow Flight SQL, Lakehouse connectors, and out-of-core spill

Hey r/dataengineering,

We just released v1.0.0 of **OpenKL**, an open-source, bare-metal C++20 columnar engine for high-throughput data processing:
https://github.com/aksel/OpenKL

As data engineers, we frequently handle workloads that are too big for in-memory Pandas but don't warrant spinning up a distributed Spark cluster. We built OpenKL to solve this middle ground on single nodes and cloud VMs.

### Key Data Engineering Features:

1. **Lakehouse Connectors (Parquet, Iceberg, Delta Lake)**:
   - Native Snappy/Zstd Parquet scanner with predicate and projection pushdown.
   - Apache Iceberg metadata manifest scanner.
   - Delta Lake transaction log (`_delta_log/`) replay.

2. **Out-of-Core NVMe Spilling**:
   - When datasets exceed machine RAM, OpenKL's cost-based optimizer streams intermediate hash tables and sort buffers to fast NVMe storage instead of failing with an OOM.

3. **Apache Arrow Flight SQL Server**:
   - Built-in gRPC Flight SQL server for cross-service, high-speed tabular streaming.
   - Secure defaults: defaults to local interface (`127.0.0.1`), token authentication, TLS support.

4. **Incremental Materialized Views (IVM)**:
   - Maintains continuous aggregations and filter views over append-only CDC / streaming event logs without recalculating the entire table from scratch.

5. **Hardware Acceleration**:
   - Native Apple Silicon Metal shaders (Unified Memory, zero CPU-GPU copy)
   - NVIDIA CUDA compute kernels
   - CPU SIMD auto-dispatch (AVX-512, AVX2, ARM NEON)

### Code Example:
```python
import openkl as okl

# Query partitioned Parquet / Iceberg table directly with SQL
result = okl.sql("""
    SELECT 
        customer_id, 
        count(*) AS txn_count, 
        sum(amount) AS total_spend
    FROM read_parquet('s3://lakehouse/transactions/*.parquet')
    WHERE status = 'SETTLED'
    GROUP BY customer_id
    HAVING total_spend > 50000
    ORDER BY total_spend DESC
""")

# Zero-copy export to PyArrow table in ~50 microseconds
arrow_tbl = result.to_arrow()
```

### Try it out:
`pip install openkl`  
Documentation & Interactive Playground: https://openkl.aqwelai.xyz  
Code & Benchmarks: https://github.com/aksel/OpenKL (Apache 2.0)

We would love feedback from fellow data engineers on our Lakehouse integration and query engine performance!
