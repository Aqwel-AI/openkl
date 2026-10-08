#!/usr/bin/env python3
"""
Example 04: Hybrid RAG (Retrieval-Augmented Generation) & Vector Embedding Search.
Demonstrates hardware-accelerated dense vector similarity, sparse BM25 lexical search,
and Reciprocal Rank Fusion (RRF) with metadata pre-filtering for LLM grounding.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import numpy as np
import openkl as okl


def main():
    print("=== Example 04: Hybrid RAG & Vector Embedding Search ===")

    # 1. Knowledge Base documents
    texts = [
        "OpenKL provides high-speed GPU accelerated columnar execution for real-time analytics",
        "Python and Pandas are widely used for exploratory data science and statistical analysis",
        "Modern LLM architectures use retrieval augmented generation blending dense and sparse vectors",
        "Autonomous driving systems fuse LiDAR sensor point clouds and high-resolution camera feeds",
        "Distributed database engines optimize execution graphs using cost-based query planners",
    ]
    doc_ids = ["DOC_ENGINE", "DOC_PYTHON", "DOC_RAG", "DOC_AUTO", "DOC_DB"]
    categories = ["systems", "analytics", "ai", "robotics", "systems"]

    # 2. Dense Semantic Embeddings (5-dim unit vectors for demonstration)
    vecs = np.array([
        [0.8, 0.2, 0.1, 0.0, 0.5],
        [0.1, 0.9, 0.3, 0.0, 0.2],
        [0.2, 0.3, 0.9, 0.1, 0.2],
        [0.0, 0.1, 0.1, 0.9, 0.3],
        [0.6, 0.1, 0.2, 0.2, 0.8],
    ], dtype=np.float32)
    # Normalize
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)

    df_docs = okl.DataFrame({
        "id": doc_ids,
        "content": texts,
        "category": categories,
        "embedding": vecs,
    })

    print(f"Loaded knowledge base with {len(df_docs)} documents.")

    # 3. Build Unified RAG Index (Dense IVF Vector + Sparse BM25 Lexical)
    print("Building unified RAG Index (Vector + BM25)...")
    df_docs.rag.build_index(vector_col="embedding", text_col="content", id_col="id")
    print(f"RAG Index Ready: {df_docs.rag.size} documents indexed, Dimension={df_docs.rag.dimension}")

    # 4. Dense Vector Search
    query_vec = [0.1, 0.2, 0.9, 0.1, 0.1]
    dense_res = df_docs.rag.search_dense(query_vec, k=2)
    print("\nDense Vector Search Results (Top 2):")
    print(dense_res)

    # 5. Hybrid Search (Dense Embeddings + Sparse BM25 with Reciprocal Rank Fusion)
    print("\nExecuting Hybrid Search with Reciprocal Rank Fusion (RRF)...")
    hybrid_res = df_docs.rag.hybrid_search(
        query_vec=query_vec,
        query_text="retrieval augmented generation dense vectors",
        k=3,
        mode="rrf",
        rrf_k=60.0,
    )
    print("\nHybrid RRF Candidates:")
    print(hybrid_res)

    print("\nFinished successfully.")


if __name__ == "__main__":
    main()
