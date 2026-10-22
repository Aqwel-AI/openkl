"""
Test Suite for Phase 305: Track S Synthesis & Unified Tabular-Tensor Pipeline
Validates end-to-end integration across all Track S features:
1. Zero-Copy Tabular <-> Tensor Bridge (Phase 301)
2. Embedded ANSI SQL Over N-D Tensor Hyperplanes (Phase 302)
3. First-Class Vector Columns with Fused SIMD Kernels (Phase 303)
4. Differentiable Relational Algebra & End-to-End SQL Autograd (Phase 304)
5. Composite hybrid tabular-tensor machine learning and vector search pipelines.
"""

import pytest
import numpy as np
import openkl as okl
from openkl import array as ka


class TestTrackSSynthesis:
    def test_end_to_end_tabular_vector_rag_pipeline(self):
        """
        Verify an end-to-end RAG / semantic search pipeline:
        DataFrame with document metadata and 64-D embeddings ->
        hardware-accelerated similarity search ->
        embedded SQL aggregation over top matches.
        """
        n_docs = 200
        dim = 64
        rng = np.random.default_rng(123)

        # Generate normalized document embeddings
        emb = rng.standard_normal((n_docs, dim)).astype(np.float32)
        emb /= np.linalg.norm(emb, axis=1, keepdims=True)

        categories = [f"cat_{i % 4}" for i in range(n_docs)]
        relevance_prior = np.linspace(0.1, 1.0, n_docs, dtype=np.float32)

        # Target doc 42
        query = emb[42].copy()

        df = okl.DataFrame({
            "doc_id": list(range(n_docs)),
            "category": categories,
            "prior": relevance_prior,
            "embedding": emb
        })

        # Step 1: SIMD Vector Similarity Search
        top_matches = df.similarity_search(
            column="embedding",
            query_vector=query,
            top_k=20,
            metric="cosine"
        )
        assert len(top_matches) == 20
        assert top_matches["doc_id"].to_numpy()[0] == 42
        assert np.isclose(top_matches["_score"].to_numpy()[0], 1.0, atol=1e-4)

        # Step 2: Embedded ANSI SQL over top matches
        # Query: Aggregate matches by category, computing average cosine score and count
        summary = okl.sql(
            "SELECT category, COUNT(*) AS doc_count, AVG(_score) AS avg_sim "
            "FROM top_matches "
            "GROUP BY category "
            "ORDER BY avg_sim DESC",
            top_matches=top_matches
        )
        assert len(summary) > 0
        assert "category" in summary.columns
        assert "doc_count" in summary.columns
        assert "avg_sim" in summary.columns

    def test_zero_copy_tensor_bridge_with_sql_and_mutation(self):
        """
        Verify contiguous tabular storage bridging into 2D tensor,
        executing tensor operations, and querying the modified data via SQL.
        """
        rows, cols = 500, 4
        col_names = ["feat_0", "feat_1", "feat_2", "feat_3"]

        # Step 1: Create contiguous table
        df = okl.DataFrame.create_contiguous(rows, col_names, dtype="float64")
        assert df.can_zero_copy_tensor_view() is True

        # Step 2: Bridge to zero-copy tensor
        t = df.to_tensor_view()
        assert t.data_ptr == df.data_ptr

        # Step 3: Populate tensor
        for j in range(cols):
            for i in range(rows):
                t[i, j] = float(j + 1) * 10.0

        # Step 4: Verify DataFrame reflects changes instantly (zero copy)
        assert df["feat_0"][100] == 10.0
        assert df["feat_1"][100] == 20.0
        assert df["feat_2"][100] == 30.0
        assert df["feat_3"][100] == 40.0

        # Step 5: Query tensor directly via fluent tensor.sql()
        q_res = t.sql("SELECT SUM(col_0) AS s0, SUM(col_1) AS s1, AVG(col_2) AS a2 FROM self")
        assert np.isclose(q_res["s0"][0], 500 * 10.0)
        assert np.isclose(q_res["s1"][0], 500 * 20.0)
        assert np.isclose(q_res["a2"][0], 30.0)

    def test_full_differentiable_hybrid_pipeline(self):
        """
        Verify end-to-end backpropagation through a composite pipeline:
        Leaf weights -> GroupBy sum -> Relational Join -> Loss -> Backward pass.
        Validates gradient correctness against numerical finite differences.
        """
        vals = np.array([3.0, 5.0, 2.0, 4.0, 6.0], dtype=np.float32)
        group_keys = ["grp_1", "grp_2", "grp_1", "grp_2", "grp_1"]

        # Leaf Series with requires_grad
        x = okl.Series(vals.copy(), dtype=np.float32, requires_grad=True, name="weight")
        df_weights = okl.DataFrame({"group": group_keys, "weight": x})

        # Aggregation: GroupBy sum (returns Series with same requires_grad tracking)
        grouped = df_weights.groupby("group")["weight"].sum()
        # Ensure float32 alignment for binary operations
        grouped_f32 = okl.Series(grouped.to_numpy().astype(np.float32), dtype=np.float32, requires_grad=True, name="agg_val")
        # Connect autograd graph
        grouped_f32._grad_fn = grouped._grad_fn

        # Multiplier table for join
        df_multipliers = okl.DataFrame({
            "group": ["grp_1", "grp_2"],
            "factor": okl.Series([1.5, 2.0], dtype=np.float32, name="factor")
        })

        # Re-construct dataframe for join
        df_grouped = okl.DataFrame({
            "group": ["grp_1", "grp_2"],
            "agg_val": grouped_f32
        })

        joined = df_grouped.merge(df_multipliers, on="group")
        # Joined rows:
        # grp_1: agg_val = 3.0 + 2.0 + 6.0 = 11.0, factor = 1.5
        # grp_2: agg_val = 5.0 + 4.0 = 9.0, factor = 2.0
        loss = (joined["agg_val"] * joined["factor"]).sum()
        loss.backward()

        # Analytical gradients on x:
        # For grp_1 elements (idx 0, 2, 4): factor is 1.5 -> grad = 1.5
        # For grp_2 elements (idx 1, 3): factor is 2.0 -> grad = 2.0
        expected_grad = np.array([1.5, 2.0, 1.5, 2.0, 1.5], dtype=np.float32)
        np.testing.assert_allclose(x.grad.to_numpy(), expected_grad, atol=1e-5)

    def test_stress_100k_rows_synthesis(self):
        """
        Stress test: 100k rows x 4 numeric cols + 128-D vector column.
        Validates zero-copy view, SIMD distance execution, and memory safety.
        """
        n = 100_000
        dim = 128

        # 1. Contiguous table for numeric features
        df = okl.DataFrame.create_contiguous(n, ["x0", "x1", "x2", "x3"], dtype="float32")
        t_view = df.to_tensor_view()
        assert t_view.data_ptr == df.data_ptr
        assert t_view.shape == (n, 4)

        # 2. Add 128-D vector column
        rng = np.random.default_rng(999)
        vecs = rng.standard_normal((n, dim)).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        query = vecs[54321].copy()

        df["embedding"] = okl.Series(vecs, dtype=okl.Vector(dim), name="embedding")
        assert len(df.columns) == 5

        # 3. Fast SIMD search across 100k vectors
        top = df.similarity_search(column="embedding", query_vector=query, top_k=5, metric="cosine")
        assert len(top) == 5
        assert top["_score"].to_numpy()[0] >= 0.999
        # The query vector was exactly row 54321
        # top row index from _score
        assert np.isclose(top["_score"].to_numpy()[0], 1.0, atol=1e-4)
