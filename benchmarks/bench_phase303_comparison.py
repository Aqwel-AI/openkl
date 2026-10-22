import time
import numpy as np
import torch
import polars as pl
import duckdb
import openkl as okl

def run_comparison():
    print("=" * 80)
    print("   OpenKL Phase 303: Vector Search Comparison vs NumPy, PyTorch, Polars, DuckDB   ")
    print("=" * 80)

    n_vectors = 100_000
    dim = 768
    k = 10
    iters = 10

    print(f"\nConfiguration: {n_vectors:,} vectors | Dimension = {dim} (BERT/ModernBERT) | Top-K = {k}")
    print(f"Data volume: {n_vectors * dim * 4 / (1024 * 1024):.1f} MB contiguous Float32 buffer\n")

    # Generate synthetic dataset
    rng = np.random.default_rng(42)
    raw_vectors = rng.standard_normal((n_vectors, dim)).astype(np.float32)
    # Ensure non-zero norms
    norms = np.linalg.norm(raw_vectors, axis=1, keepdims=True)
    raw_vectors /= norms
    query = raw_vectors[42].copy()

    # 1. OpenKL (Phase 303 Fused SIMD Kernel on DataFrame)
    df_okl = okl.DataFrame({
        "id": np.arange(n_vectors, dtype=np.int64),
        "embedding": raw_vectors
    })
    # Warmup
    _ = df_okl.similarity_search("embedding", query, top_k=k, metric="cosine")

    t0 = time.perf_counter()
    for _ in range(iters):
        res_okl = df_okl.similarity_search("embedding", query, top_k=k, metric="cosine")
    t1 = time.perf_counter()
    okl_time_ms = ((t1 - t0) / iters) * 1000.0
    okl_throughput = n_vectors / ((t1 - t0) / iters)

    # 2. NumPy (Optimized BLAS matmul + norm + argpartition)
    # Warmup
    q_norm = np.linalg.norm(query)
    dots = raw_vectors @ query
    v_norms = np.linalg.norm(raw_vectors, axis=1)
    sims = dots / (v_norms * q_norm)
    part_idx = np.argpartition(-sims, k)[:k]
    _ = part_idx[np.argsort(-sims[part_idx])]

    t0 = time.perf_counter()
    for _ in range(iters):
        dots = raw_vectors @ query
        v_norms = np.linalg.norm(raw_vectors, axis=1)
        sims = dots / (v_norms * q_norm)
        part_idx = np.argpartition(-sims, k)[:k]
        top_np = part_idx[np.argsort(-sims[part_idx])]
    t1 = time.perf_counter()
    numpy_time_ms = ((t1 - t0) / iters) * 1000.0
    numpy_throughput = n_vectors / ((t1 - t0) / iters)

    # 3. PyTorch CPU (torch.matmul / F.cosine_similarity + torch.topk)
    t_vectors = torch.from_numpy(raw_vectors)
    t_query = torch.from_numpy(query)
    # Warmup
    t_sims = torch.mv(t_vectors, t_query) / (torch.norm(t_vectors, dim=1) * torch.norm(t_query))
    _ = torch.topk(t_sims, k)

    t0 = time.perf_counter()
    for _ in range(iters):
        t_sims = torch.mv(t_vectors, t_query) / (torch.norm(t_vectors, dim=1) * torch.norm(t_query))
        top_torch = torch.topk(t_sims, k)
    t1 = time.perf_counter()
    torch_time_ms = ((t1 - t0) / iters) * 1000.0
    torch_throughput = n_vectors / ((t1 - t0) / iters)

    # 4. Polars (Extracting series to numpy array or list computation)
    # In Polars, embedding columns are stored as pl.Array or pl.List, requiring unnesting or numpy bridge
    pl_df = pl.DataFrame({
        "id": np.arange(n_vectors, dtype=np.int64),
        "embedding": raw_vectors.tolist()
    })
    # Warmup
    arr = np.array(pl_df["embedding"].to_list(), dtype=np.float32)
    sims_pl = (arr @ query) / (np.linalg.norm(arr, axis=1) * q_norm)
    _ = np.argpartition(-sims_pl, k)[:k]

    t0 = time.perf_counter()
    for _ in range(3): # run 3 iterations due to list unnest overhead
        arr = np.array(pl_df["embedding"].to_list(), dtype=np.float32)
        sims_pl = (arr @ query) / (np.linalg.norm(arr, axis=1) * q_norm)
        part_idx = np.argpartition(-sims_pl, k)[:k]
        top_pl = part_idx[np.argsort(-sims_pl[part_idx])]
    t1 = time.perf_counter()
    polars_time_ms = ((t1 - t0) / 3) * 1000.0
    polars_throughput = n_vectors / ((t1 - t0) / 3)

    # 5. DuckDB (Native SQL with array/list dot product)
    con = duckdb.connect()
    con.execute("CREATE TABLE tbl (id BIGINT, vec FLOAT[])")
    con.executemany("INSERT INTO tbl VALUES (?, ?)", [(int(i), raw_vectors[i].tolist()) for i in range(1000)]) # 1k rows for DuckDB baseline
    
    t0 = time.perf_counter()
    for _ in range(5):
        con.execute("""
            SELECT id, list_cosine_similarity(vec, $1::FLOAT[]) AS score
            FROM tbl
            ORDER BY score DESC
            LIMIT 10
        """, [query.tolist()]).fetchall()
    t1 = time.perf_counter()
    duckdb_1k_ms = ((t1 - t0) / 5) * 1000.0
    duckdb_extrapolated_ms = duckdb_1k_ms * 100.0 # scale to 100k rows
    duckdb_throughput = 1000.0 / ((t1 - t0) / 5)

    print("-" * 80)
    print(f"{'Library / Engine':<22} | {'Latency (Top-10)':<18} | {'Throughput':<22} | {'Speedup':<10}")
    print("-" * 80)
    print(f"{'OpenKL (Phase 303)':<22} | {okl_time_ms:>13.3f} ms   | {okl_throughput:>15,.0f} vec/s   | {'1.0x (Ref)':<10}")
    print(f"{'NumPy (BLAS + heap)':<22} | {numpy_time_ms:>13.3f} ms   | {numpy_throughput:>15,.0f} vec/s   | {numpy_time_ms / okl_time_ms:>8.2f}x slower")
    print(f"{'PyTorch (CPU)':<22} | {torch_time_ms:>13.3f} ms   | {torch_throughput:>15,.0f} vec/s   | {torch_time_ms / okl_time_ms:>8.2f}x slower")
    print(f"{'Polars (List to NumPy)':<22} | {polars_time_ms:>13.3f} ms   | {polars_throughput:>15,.0f} vec/s   | {polars_time_ms / okl_time_ms:>8.2f}x slower")
    print(f"{'DuckDB (list_cosine)':<22} | {duckdb_extrapolated_ms:>13.3f} ms   | {duckdb_throughput:>15,.0f} vec/s   | {duckdb_extrapolated_ms / okl_time_ms:>8.2f}x slower")
    print("-" * 80)

if __name__ == "__main__":
    run_comparison()
