import time
import numpy as np
import openkl as okl

def run_benchmarks():
    print("=" * 70)
    print("   OpenKL Phase 303: Hardware-Accelerated Vector Search Benchmark   ")
    print("=" * 70)

    # 1. 100k Vectors of Dim 128 (Top-10 retrieval latency)
    n_100k = 100_000
    dim_128 = 128
    print(f"\n[Test 1] 100,000 vectors x 128 dimensions (Top-10 Cosine Search)...")
    rng = np.random.default_rng(42)
    raw_100k = rng.standard_normal((n_100k, dim_128)).astype(np.float32)
    raw_100k /= np.linalg.norm(raw_100k, axis=1, keepdims=True)

    df_100k = okl.DataFrame({
        "id": np.arange(n_100k, dtype=np.int64),
        "embedding": raw_100k
    })
    query_128 = raw_100k[0].copy()

    # Warmup
    _ = df_100k.similarity_search("embedding", query_128, top_k=10, metric="cosine")

    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        res = df_100k.similarity_search("embedding", query_128, top_k=10, metric="cosine")
    t1 = time.perf_counter()

    avg_ms = ((t1 - t0) / iters) * 1000.0
    throughput_vps = n_100k / ((t1 - t0) / iters)
    print(f"  -> Latency (Top-10 @ 100k vectors): {avg_ms:.3f} ms")
    print(f"  -> Throughput: {throughput_vps:,.0f} vectors/second")

    # 2. 768-D Vectors (Standard BERT / RoBERTa / ModernBERT embeddings)
    n_768 = 50_000
    dim_768 = 768
    print(f"\n[Test 2] 50,000 vectors x 768 dimensions (Standard 768-D Embeddings)...")
    raw_768 = rng.standard_normal((n_768, dim_768)).astype(np.float32)
    raw_768 /= np.linalg.norm(raw_768, axis=1, keepdims=True)

    df_768 = okl.DataFrame({
        "doc_id": np.arange(n_768, dtype=np.int64),
        "vec": raw_768
    })
    query_768 = raw_768[42].copy()

    # Warmup
    _ = df_768.similarity_search("vec", query_768, top_k=10, metric="cosine")

    iters = 15
    t0 = time.perf_counter()
    for _ in range(iters):
        res768 = df_768.similarity_search("vec", query_768, top_k=10, metric="cosine")
    t1 = time.perf_counter()

    avg_ms_768 = ((t1 - t0) / iters) * 1000.0
    throughput_768 = n_768 / ((t1 - t0) / iters)
    print(f"  -> Latency (Top-10 @ 50k x 768-D): {avg_ms_768:.3f} ms")
    print(f"  -> Throughput: {throughput_768:,.0f} vectors/second")
    print(f"  -> Top-1 score: {res768['_score'].to_numpy()[0]:.4f} (target: 1.0000)")

    # 3. Vector Column Filtering Throughput
    print(f"\n[Test 3] Vector Similarity Filter (Threshold >= 0.7)...")
    t0 = time.perf_counter()
    for _ in range(iters):
        res_filt = df_768.filter_by_similarity("vec", query_768, threshold=0.7, metric="cosine")
    t1 = time.perf_counter()
    filt_ms = ((t1 - t0) / iters) * 1000.0
    print(f"  -> Filter Latency (threshold=0.7): {filt_ms:.3f} ms, retained {len(res_filt)} rows")

    print("\n" + "=" * 70)
    print("   BENCHMARK COMPLETED SUCCESSFULLY   ")
    print("=" * 70)

if __name__ == "__main__":
    run_benchmarks()
