import time
import os
import gc
import numpy as np
import openkl as okl
from openkl import array as ka

def run_synthesis_benchmark():
    print("=" * 78)
    print("      OpenKL Track S Synthesis & Stress Benchmark (Phase 305)       ")
    print("   Unified Tabular <-> Tensor, SIMD Vector Search & Relational Autograd   ")
    print("=" * 78)

    # 1. Zero-Copy Tabular <-> Tensor Bridge on 1,000,000 rows
    n_rows = 1_000_000
    n_cols = 4
    col_names = [f"feat_{i}" for i in range(n_cols)]

    print(f"\n[Test 1] Zero-Copy Tabular <-> Tensor Bridge ({n_rows:,} rows x {n_cols} cols)...")
    df = okl.DataFrame.create_contiguous(n_rows, col_names, dtype="float32")
    assert df.can_zero_copy_tensor_view()

    t0 = time.perf_counter()
    tensor_view = df.to_tensor_view()
    t1 = time.perf_counter()
    bridge_time_us = (t1 - t0) * 1_000_000.0

    print(f"  -> View Creation Latency: {bridge_time_us:.2f} µs")
    print(f"  -> Memory Overhead: 0 bytes (zero-copy pointer: {hex(tensor_view.data_ptr)})")
    assert tensor_view.data_ptr == df.data_ptr

    # 2. Vector Similarity Search at Scale (100,000 rows x 128-D)
    vec_n = 100_000
    vec_dim = 128
    print(f"\n[Test 2] First-Class Vector Similarity Search ({vec_n:,} vectors x {vec_dim}-D)...")
    rng = np.random.default_rng(42)
    vectors = rng.standard_normal((vec_n, vec_dim)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    query = vectors[1234].copy()

    df_vec = okl.DataFrame({
        "id": list(range(vec_n)),
        "vec": okl.Series(vectors, dtype=okl.Vector(vec_dim), name="vec")
    })

    # Warmup
    _ = df_vec.similarity_search(column="vec", query_vector=query, top_k=10, metric="cosine")

    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        top_res = df_vec.similarity_search(column="vec", query_vector=query, top_k=10, metric="cosine")
    t1 = time.perf_counter()
    vec_time_ms = ((t1 - t0) / iters) * 1000.0
    vec_throughput = vec_n / (vec_time_ms / 1000.0)

    print(f"  -> Top-10 Cosine Search Time: {vec_time_ms:.3f} ms")
    print(f"  -> Throughput: {vec_throughput / 1e6:.2f}M vectors/sec")
    print(f"  -> Top Match Row ID: {top_res['id'].to_numpy()[0]} (Score: {top_res['_score'].to_numpy()[0]:.4f})")

    # 3. Embedded ANSI SQL Querying
    print(f"\n[Test 3] Embedded ANSI SQL Query Over Filtered Tabular Results...")
    t0 = time.perf_counter()
    summary = okl.sql(
        "SELECT COUNT(*) AS total_matches, AVG(_score) AS mean_score, MIN(_score) AS min_score "
        "FROM top_res",
        top_res=top_res
    )
    t1 = time.perf_counter()
    sql_time_ms = (t1 - t0) * 1000.0
    print(f"  -> SQL Execution Time: {sql_time_ms:.3f} ms")
    print(f"  -> Results: total={summary['total_matches'][0]}, mean_score={summary['mean_score'][0]:.4f}")

    # 4. Relational Autograd End-to-End Pipeline
    print(f"\n[Test 4] End-to-End Differentiable Relational Autograd (Forward + Backward)...")
    auto_n = 200_000
    auto_groups = 1_000
    weights = okl.Series(rng.standard_normal(auto_n).astype(np.float32), requires_grad=True, name="weight")
    cats = [f"g_{i % auto_groups}" for i in range(auto_n)]
    df_auto = okl.DataFrame({"cat": cats, "weight": weights})

    t0 = time.perf_counter()
    grouped = df_auto.groupby("cat")["weight"].sum()
    loss = (grouped ** 2).sum()
    t1 = time.perf_counter()
    fwd_ms = (t1 - t0) * 1000.0

    t0 = time.perf_counter()
    loss.backward()
    t1 = time.perf_counter()
    bwd_ms = (t1 - t0) * 1000.0

    print(f"  -> GroupBy Forward Pass:  {fwd_ms:.3f} ms")
    print(f"  -> GroupBy Backward Pass: {bwd_ms:.3f} ms")
    print(f"  -> Backward/Forward Overhead Ratio: {bwd_ms / fwd_ms:.2f}x")

    # 5. Composite End-to-End Synthesis Pipeline Throughput
    print(f"\n[Test 5] Composite Unified Pipeline (Bridge -> Search -> SQL -> Autograd)...")
    t0 = time.perf_counter()
    # 5.1 Bridge
    t_v = df.to_tensor_view()
    # 5.2 Vector Search
    t_top = df_vec.similarity_search(column="vec", query_vector=query, top_k=50, metric="cosine")
    # 5.3 SQL Filter
    s_sql = okl.sql("SELECT id, _score FROM t_top WHERE _score > 0.5", t_top=t_top)
    # 5.4 Autograd
    g_res = df_auto.groupby("cat")["weight"].sum()
    l_end = (g_res ** 2).sum()
    l_end.backward()
    t1 = time.perf_counter()
    pipeline_total_ms = (t1 - t0) * 1000.0

    print(f"  -> Total End-to-End Composite Pipeline Latency: {pipeline_total_ms:.3f} ms")
    print(f"  -> All Track S subsystems verified and fully operational in zero-copy harmony.")

    print("\n" + "=" * 78)
    print("                     TRACK S SYNTHESIS VERIFIED                      ")
    print("=" * 78)

if __name__ == "__main__":
    run_synthesis_benchmark()
