import pytest
import numpy as np
import openkl as okl
from openkl.rag import (
    BM25Index,
    HybridRAGIndex,
    HybridFusionMode,
    bm25,
    fuse_rrf,
    fuse_linear,
)


def test_bm25_standalone():
    corpus = [
        "OpenKL is a high-speed GPU accelerated dataframe library",
        "Python and Pandas are widely used for data science and analysis",
        "Retrieval augmented generation blends dense embeddings and sparse BM25 retrieval",
        "Modern GPUs provide massively parallel compute for deep learning models",
    ]
    results = bm25(corpus, "OpenKL GPU dataframe", top_k=2)
    assert len(results) > 0
    top_doc_id, top_score = results[0]
    assert top_doc_id == 0
    assert top_score > 0.0

    idx = BM25Index(1.5, 0.75)
    idx.build_corpus(corpus)
    assert idx.num_documents == 4
    assert idx.vocab_size > 15
    assert idx.avg_doc_len > 5.0

    hits = idx.search("deep learning", top_k=2)
    assert len(hits) > 0
    assert hits[0][0] == 3


def test_rag_accessor_build():
    vecs = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float32)

    texts = [
        "Financial market trading algorithms and order books",
        "Biomedical genomic sequencing and bioinformatics pipeline",
        "Autonomous driving perception and lidar point cloud fusion",
        "Cloud database query engine with distributed query planning",
    ]
    ids = ["doc_fin", "doc_bio", "doc_auto", "doc_cloud"]
    categories = [10, 20, 30, 40]

    df = okl.DataFrame({
        "embedding": vecs,
        "content": texts,
        "doc_id": ids,
        "cat_id": categories,
    })

    assert not df.rag.is_indexed
    assert df.rag.size == 0

    idx = df.rag.build_index(vector_col="embedding", text_col="content", id_col="doc_id")
    assert df.rag.is_indexed
    assert df.rag.dimension == 4
    assert df.rag.size == 4
    assert idx is not None


def test_rag_dense_search():
    vecs = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float32)

    texts = [
        "Financial market trading algorithms",
        "Biomedical genomic sequencing",
        "Autonomous driving perception",
        "Cloud database query engine",
    ]

    df = okl.DataFrame({
        "embedding": vecs,
        "content": texts,
        "id": ["d1", "d2", "d3", "d4"],
    })
    df.rag.build_index(vector_col="embedding", text_col="content", id_col="id")

    query_vec = [0.95, 0.05, 0.0, 0.0]
    res_df = df.rag.search_dense(query_vec, k=2)

    assert len(res_df) == 2
    assert "index" in res_df.columns
    assert "id" in res_df.columns
    assert "text" in res_df.columns
    assert "dense_score" in res_df.columns

    # Top match must be d1
    assert res_df["id"].iloc[0] == "d1"
    assert res_df["index"].iloc[0] == 0


def test_rag_sparse_search():
    vecs = np.eye(4, dtype=np.float32)
    texts = [
        "Financial market trading algorithms",
        "Biomedical genomic sequencing",
        "Autonomous driving perception",
        "Cloud database query engine",
    ]

    df = okl.DataFrame({
        "embedding": vecs,
        "content": texts,
        "id": ["d1", "d2", "d3", "d4"],
    })
    df.rag.build_index(vector_col="embedding", text_col="content", id_col="id")

    res_df = df.rag.search_sparse("genomic sequencing", k=2)
    assert len(res_df) > 0
    assert res_df["id"].iloc[0] == "d2"
    assert res_df["sparse_score"].iloc[0] > 0.0


def test_rag_hybrid_rrf_and_linear():
    vecs = np.eye(4, dtype=np.float32)
    texts = [
        "Financial market trading algorithms",
        "Biomedical genomic sequencing",
        "Autonomous driving perception",
        "Cloud database query engine",
    ]

    df = okl.DataFrame({
        "embedding": vecs,
        "content": texts,
        "id": ["d1", "d2", "d3", "d4"],
    })
    df.rag.build_index(vector_col="embedding", text_col="content", id_col="id")

    # RRF mode
    res_rrf = df.rag.hybrid_search(
        query_vec=[0.0, 0.0, 1.0, 0.0],
        query_text="cloud database",
        k=2,
        mode="rrf",
        rrf_k=60.0,
    )
    assert len(res_rrf) == 2
    assert "hybrid_score" in res_rrf.columns
    assert res_rrf["hybrid_score"].iloc[0] > 0.0

    # Linear blend mode
    res_lin = df.rag.hybrid_search(
        query_vec=[0.0, 0.0, 0.0, 1.0],
        query_text="cloud engine",
        k=2,
        mode="linear",
        alpha=0.7,
    )
    assert len(res_lin) == 2
    assert res_lin["id"].iloc[0] == "d4"


def test_rag_filtering_and_metadata():
    vecs = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.9, 0.1, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float32)

    texts = [
        "High frequency trading venue A",
        "High frequency trading venue B",
        "Lidar radar perception sensor fusion",
        "Distributed consensus raft protocol",
    ]

    categories = [1, 2, 3, 4]
    costs = [10.5, 20.0, 30.2, 40.8]

    df = okl.DataFrame({
        "embedding": vecs,
        "content": texts,
        "id": ["doc1", "doc2", "doc3", "doc4"],
        "category": categories,
        "cost": costs,
    })
    df.rag.build_index(vector_col="embedding", text_col="content", id_col="id")

    # Exclude doc1 with filter mask
    mask = okl.Series(np.array([0, 1, 1, 1], dtype=np.uint8))
    res = df.rag.search_dense(
        query_vec=[1.0, 0.0, 0.0, 0.0],
        k=2,
        filter_mask=mask,
        metadata_cols=["category", "cost"],
    )

    assert len(res) == 2
    assert res["id"].iloc[0] == "doc2"  # doc1 was excluded
    assert "category" in res.columns
    assert "cost" in res.columns
    assert res["category"].iloc[0] == 2
    assert abs(res["cost"].iloc[0] - 20.0) < 1e-4
