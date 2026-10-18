import math
import pytest
import numpy as np
import openkl as okl
import openkl.numpy as knp
import openkl.vector as kv
from openkl.vector import (
    DistanceMetric,
    IndexAlgorithm,
    VectorFusionMode,
    HNSWConfig,
    VectorRAGConfig,
    vector_distance,
    query_distances,
    pairwise_distances,
    batch_top_k,
    ProductQuantizer,
    IVFPQIndex,
    HNSWIndex,
    BM25Index,
    HybridRAGIndex,
    UnifiedVectorIndex,
)


# =============================================================================
# Phase 246: High-Throughput Distance Kernels & Metric Engine
# =============================================================================

def test_phase246_single_vector_distances():
    """Verify single vector distance kernels against NumPy ground truth."""
    np.random.seed(42)
    u = np.random.randn(64).astype(np.float32)
    v = np.random.randn(64).astype(np.float32)

    # Dot Product
    dot_np = float(np.dot(u, v))
    dot_kv = vector_distance(u, v, "dot")
    assert abs(dot_np - dot_kv) < 1e-4

    # Squared L2
    sql2_np = float(np.sum((u - v) ** 2))
    sql2_kv = vector_distance(u, v, "squared_l2")
    assert abs(sql2_np - sql2_kv) < 1e-4

    # Euclidean L2
    l2_np = float(np.linalg.norm(u - v))
    l2_kv = vector_distance(u, v, "euclidean")
    assert abs(l2_np - l2_kv) < 1e-4

    # Manhattan L1
    l1_np = float(np.sum(np.abs(u - v)))
    l1_kv = vector_distance(u, v, "manhattan")
    assert abs(l1_np - l1_kv) < 1e-4

    # Cosine Distance: 1 - (u . v) / (||u|| * ||v||)
    cos_sim = float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)))
    cos_dist_np = 1.0 - cos_sim
    cos_dist_kv = vector_distance(u, v, "cosine")
    assert abs(cos_dist_np - cos_dist_kv) < 1e-4


def test_phase246_query_distances():
    """Verify 1-to-N query distances across a matrix of vectors."""
    np.random.seed(123)
    query = np.random.randn(32).astype(np.float32)
    matrix = np.random.randn(50, 32).astype(np.float32)

    dists_np = np.sum((matrix - query) ** 2, axis=1)
    dists_kv = query_distances(query, matrix, "squared_l2").to_numpy()

    assert np.allclose(dists_np, dists_kv, atol=1e-4)


def test_phase246_pairwise_distances():
    """Verify N-to-M pairwise distances matrix evaluation."""
    np.random.seed(456)
    X = np.random.randn(10, 16).astype(np.float32)
    Y = np.random.randn(20, 16).astype(np.float32)

    # NumPy reference pairwise Euclidean distance
    diff = X[:, np.newaxis, :] - Y[np.newaxis, :, :]
    pw_np = np.sqrt(np.sum(diff ** 2, axis=-1))

    pw_kv = pairwise_distances(X, Y, "euclidean").to_numpy()
    assert pw_kv.shape == (10, 20)
    assert np.allclose(pw_np, pw_kv, atol=1e-4)


def test_phase246_batch_top_k():
    """Verify batch top-k search with scores matrix."""
    np.random.seed(789)
    queries = np.random.randn(5, 16).astype(np.float32)
    vectors = np.random.randn(100, 16).astype(np.float32)

    inds, scos = batch_top_k(queries, vectors, k=5, metric="squared_l2")
    inds_np = inds.to_numpy()
    scos_np = scos.to_numpy()

    assert inds_np.shape == (5, 5)
    assert scos_np.shape == (5, 5)

    # Verify each query's top result against brute force argmin
    for i in range(5):
        dists = np.sum((vectors - queries[i]) ** 2, axis=1)
        sorted_indices = np.argsort(dists)[:5]
        assert np.array_equal(inds_np[i], sorted_indices)


# =============================================================================
# Phase 247: Product Quantization (PQ) & Quantized Inverted File Index (IVF-PQ)
# =============================================================================

def test_phase247_product_quantizer_compression_and_adc():
    """Verify Product Quantizer training, codebook encoding, decoding, and ADC table."""
    np.random.seed(101)
    N, D, M, K = 200, 32, 4, 16
    data = np.random.randn(N, D).astype(np.float32)

    pq = ProductQuantizer(dim=D, num_subvectors=M, num_centroids=K)
    pq.train(data, max_iters=15)
    assert pq.is_trained
    assert pq.dim == D
    assert pq.num_subvectors == M
    assert pq.sub_dim == D // M
    assert pq.num_centroids == K

    # Encoding
    codes = pq.encode(data)
    assert codes.shape == (N, M)
    assert codes.dtype == "uint8"

    # Decoding and reconstruction error
    decoded = pq.decode(codes).to_numpy()
    assert decoded.shape == (N, D)
    mse = np.mean((data - decoded) ** 2)
    assert mse < 1.0, f"Reconstruction MSE {mse} must be reasonable"

    # ADC distance table
    query = data[0]
    adc_table = pq.compute_adc_table(query).to_numpy()
    assert adc_table.shape == (M, K)

    # Compute ADC distances
    adc_dists = pq.adc_distances(query, codes).to_numpy()
    assert adc_dists.shape == (N,)
    assert adc_dists[0] == pytest.approx(np.min(adc_dists), abs=1e-3)


def test_phase247_ivf_pq_index_search():
    """Verify IVF-PQ inverted list clustering and approximate nearest neighbor recall."""
    np.random.seed(202)
    N, D, nlist, M, K = 300, 32, 8, 4, 16
    data = np.random.randn(N, D).astype(np.float32)

    index = IVFPQIndex(dim=D, nlist=nlist, num_subvectors=M, metric="squared_l2")
    index.build(data, max_iters=15)

    assert index.size == N
    assert index.dim == D
    assert index.nlist == nlist
    assert index.num_subvectors == M
    assert index.compression_ratio > 1.0

    # Search query
    query = data[10:11]
    inds, scos = index.search(query, k=5, nprobe=4)
    inds_arr = inds.to_numpy()
    assert inds_arr.shape == (1, 5)

    # Query was in dataset, so it should be among retrieved neighbors
    assert 10 in inds_arr[0]


# =============================================================================
# Phase 248: Hierarchical Navigable Small World (HNSW)
# =============================================================================

def test_phase248_hnsw_construction_and_recall():
    """Verify HNSW multi-level skip-graph construction and high top-1 search recall."""
    np.random.seed(303)
    N, D = 150, 16
    data = np.random.randn(N, D).astype(np.float32)
    # Normalize for cosine similarity
    data = data / np.linalg.norm(data, axis=1, keepdims=True)

    hnsw = HNSWIndex(dim=D, metric="cosine", m=16, ef_construction=64, ef_search=32)
    hnsw.build(data)

    assert hnsw.size == N
    assert hnsw.dim == D
    assert hnsw.max_level >= 0

    # Test top-1 recall for multiple queries
    hits = 0
    test_queries = data[:20]
    inds, scos = hnsw.search(test_queries, k=1)
    inds_np = inds.to_numpy()
    for i in range(20):
        if inds_np[i, 0] == i:
            hits += 1

    recall = hits / 20.0
    assert recall >= 0.90, f"HNSW top-1 recall {recall} below 90%"


def test_phase248_hnsw_incremental_add():
    """Verify incremental dynamic insertions into HNSW graph."""
    np.random.seed(404)
    D = 8
    hnsw = HNSWIndex(dim=D, metric="cosine", m=8)

    v1 = np.ones(D, dtype=np.float32)
    v2 = np.zeros(D, dtype=np.float32)
    v2[0] = 5.0

    id1 = hnsw.add(v1, 1001)
    id2 = hnsw.add(v2, 2002)

    assert id1 == 1001
    assert id2 == 2002
    assert hnsw.size == 2

    # Query with v1
    inds, scos = hnsw.search(v1.reshape(1, -1), k=1)
    assert inds.to_numpy()[0, 0] == 1001


# =============================================================================
# Phase 249: Hybrid Dense-Sparse RAG Search (BM25 + HNSW + RRF)
# =============================================================================

def test_phase249_bm25_lexical_search():
    """Verify BM25 lexical inverted index tokenization, IDF, and keyword search."""
    bm25 = BM25Index(k1=1.5, b=0.75)
    corpus = [
        "openkl high performance hardware accelerated columnar query engine",
        "approximate nearest neighbor vector search with hierarchical navigable small world graphs",
        "product quantization for vector compression and inverted file index ivf",
        "hybrid rag retrieval combining dense embeddings and sparse bm25 lexical matching",
        "deep learning transformer serving with flash attention and paged kv cache"
    ]
    bm25.build(corpus)

    assert bm25.num_documents == 5
    assert bm25.avg_doc_len > 0
    assert bm25.vocab_size > 10

    # Search for "hybrid rag"
    results = bm25.search("hybrid rag", top_k=2)
    assert len(results) > 0
    top_doc_id, top_score = results[0]
    assert top_doc_id == 3  # Document 3 is "hybrid rag retrieval..."


def test_phase249_hybrid_rag_fusion():
    """Verify HybridRAGIndex multi-modal search and Reciprocal Rank Fusion."""
    np.random.seed(505)
    D = 8
    hybrid = HybridRAGIndex(dim=D, mode="rrf", rrf_k=60.0)

    # 4 documents with text and dense embeddings
    docs = [
        "vector database indexing and fast similarity search",
        "apple metal and nvidia cuda gpu computing",
        "hybrid rag reciprocal rank fusion retrieval engine",
        "openkl dataframe and series columnar memory"
    ]
    vecs = np.random.randn(4, D).astype(np.float32)
    vecs = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    hybrid.build(docs, vecs)
    assert hybrid.size == 4

    # Query matching doc 2 lexically and semantically
    q_text = "hybrid rag reciprocal rank fusion"
    q_vec = vecs[2]

    hits = hybrid.search(q_text, q_vec, k=2, mode="rrf")
    assert len(hits) == 2
    top_hit = hits[0]
    assert top_hit.doc_id == 2
    assert "hybrid rag" in top_hit.text
    assert top_hit.fused_score > 0.0

    # Test Linear Combination mode
    linear_hits = hybrid.search(q_text, q_vec, k=2, mode="linear", alpha=0.7)
    assert len(linear_hits) == 2
    assert linear_hits[0].doc_id == 2


# =============================================================================
# Phase 250: Unified Vector Search Engine
# =============================================================================

def test_phase250_unified_vector_index_flat():
    """Verify UnifiedVectorIndex with Flat brute-force backend and dynamic soft deletion."""
    np.random.seed(606)
    D = 16
    idx = UnifiedVectorIndex(dim=D, algorithm="flat", metric="squared_l2")

    vectors = np.random.randn(20, D).astype(np.float32)
    idx.build(vectors)
    assert idx.size == 20
    assert idx.dim == D

    # Search query matching vector 5
    q = vectors[5:6]
    inds, scos = idx.search(q, k=3)
    inds_arr = inds.to_numpy()
    assert inds_arr[0, 0] == 5
    assert scos.to_numpy()[0, 0] == pytest.approx(0.0, abs=1e-4)

    # Remove vector 5
    idx.remove(5)
    assert idx.size == 19

    # Re-search vector 5; it should no longer be returned
    inds_after, _ = idx.search(q, k=3)
    assert 5 not in inds_after.to_numpy()[0]


def test_phase250_unified_vector_index_hnsw():
    """Verify UnifiedVectorIndex with HNSW backend, custom IDs, and filter pushdown."""
    np.random.seed(707)
    D = 8
    idx = UnifiedVectorIndex(dim=D, algorithm="hnsw", metric="cosine", m=16)

    v1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v2 = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    v3 = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

    idx.add(v1, 100)
    idx.add(v2, 200)
    idx.add(v3, 300)
    assert idx.size == 3

    # Search query near v2
    inds, scos = idx.search(v2, k=1)
    assert inds.to_numpy()[0, 0] == 200
    assert scos.to_numpy()[0, 0] == pytest.approx(1.0, abs=1e-4)

    # Filter pushdown mask: mask out ID 200
    mask = np.ones(301, dtype=np.uint8)
    mask[200] = 0
    inds_filtered, _ = idx.search(v2, k=1, filter_mask=mask)
    assert inds_filtered.to_numpy()[0, 0] != 200


def test_phase250_openkl_numpy_integration():
    """Verify integration through openkl.numpy.vector namespace."""
    assert hasattr(knp, "vector")
    assert hasattr(knp.vector, "HNSWIndex")
    assert hasattr(knp.vector, "ProductQuantizer")
    assert hasattr(knp.vector, "UnifiedVectorIndex")
    assert hasattr(knp.vector, "vector_distance")
