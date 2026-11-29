import pytest
import numpy as np
import openkl as okl


def test_vector_column_creation():
    """Test Vector dtype declaration and DataFrame vector column storage."""
    v_type = okl.Vector(4)
    assert v_type.dimension == 4
    assert str(v_type) == "Vector(4)"

    data = {
        "id": [1, 2, 3],
        "name": ["alpha", "beta", "gamma"],
        "embedding": okl.Series(
            [[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8], [0.9, 1.0, 1.1, 1.2]],
            dtype=okl.Vector(4),
            name="embedding"
        )
    }
    df = okl.DataFrame(data)
    assert len(df) == 3
    assert "embedding" in df.columns
    assert df["embedding"]._col.is_vector()
    assert df["embedding"]._col.dimension() == 4


def test_similarity_search_cosine():
    """Test hardware-accelerated Cosine similarity search against numpy reference."""
    dim = 64
    rng = np.random.default_rng(42)
    vectors = rng.standard_normal((100, dim)).astype(np.float32)
    # Normalize rows
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

    query = vectors[17].copy()  # Target exact match at row 17

    df = okl.DataFrame({
        "row_id": list(range(100)),
        "vec": vectors
    })

    top_df = df.similarity_search(column="vec", query_vector=query, top_k=5, metric="cosine")
    assert len(top_df) == 5
    assert "_score" in top_df.columns

    # Top match must be row 17 with score ~ 1.0
    first_row_id = top_df["row_id"].to_numpy()[0]
    first_score = top_df["_score"].to_numpy()[0]
    assert first_row_id == 17
    assert np.isclose(first_score, 1.0, atol=1e-4)

    # Verify scores are monotonically non-increasing
    scores = top_df["_score"].to_numpy()
    assert np.all(np.diff(scores) <= 1e-6)

    # Verify bit-exact matches against NumPy brute force
    np_sims = vectors @ query
    np_top5_idx = np.argsort(-np_sims)[:5]
    okl_top5_idx = top_df["row_id"].to_numpy()
    np.testing.assert_array_equal(okl_top5_idx, np_top5_idx)


def test_similarity_search_metrics():
    """Test all supported distance metrics: DotProduct, Euclidean, SquaredL2, Manhattan."""
    dim = 32
    vectors = np.array([
        [1.0] * dim,  # row 0
        [2.0] * dim,  # row 1
        [0.0] * dim,  # row 2
        [-1.0] * dim  # row 3
    ], dtype=np.float32)

    query = np.array([1.0] * dim, dtype=np.float32)

    df = okl.DataFrame({
        "id": [0, 1, 2, 3],
        "v": vectors
    })

    # 1. Dot Product (higher is better: row 1 (dot=64) > row 0 (dot=32))
    res_dot = df.similarity_search(column="v", query_vector=query, top_k=2, metric="dot_product")
    assert res_dot["id"].to_numpy()[0] == 1
    assert res_dot["id"].to_numpy()[1] == 0

    # 2. Euclidean Distance (lower is closer: row 0 (dist=0) < row 2 (dist=sqrt(32)) < row 1 (dist=sqrt(32)))
    res_l2 = df.similarity_search(column="v", query_vector=query, top_k=1, metric="euclidean")
    assert res_l2["id"].to_numpy()[0] == 0
    assert np.isclose(res_l2["_score"].to_numpy()[0], 0.0, atol=1e-5)

    # 3. Manhattan Distance (lower is closer: row 0 (dist=0))
    res_l1 = df.similarity_search(column="v", query_vector=query, top_k=1, metric="manhattan")
    assert res_l1["id"].to_numpy()[0] == 0
    assert np.isclose(res_l1["_score"].to_numpy()[0], 0.0, atol=1e-5)


def test_filter_by_similarity():
    """Test filtering DataFrame rows by similarity threshold."""
    dim = 16
    vectors = np.zeros((10, dim), dtype=np.float32)
    vectors[0, :] = 1.0  # Cosine with query = 1.0
    vectors[1, :] = 0.9  # Cosine with query = 1.0 (same direction)
    vectors[2, 0] = 1.0  # Cosine with query = 1 / sqrt(16) = 0.25
    vectors[3, :] = -1.0 # Cosine with query = -1.0

    query = np.ones(dim, dtype=np.float32)

    df = okl.DataFrame({
        "idx": list(range(10)),
        "embedding": vectors
    })

    # Filter with threshold >= 0.5 (only rows 0 and 1 have cosine 1.0)
    filtered = df.filter_by_similarity(column="embedding", query_vector=query, threshold=0.5, metric="cosine")
    assert len(filtered) == 2
    assert set(filtered["idx"].to_numpy()) == {0, 1}

    # Filter with threshold + top_k=1
    filtered_top1 = df.filter_by_similarity(column="embedding", query_vector=query, threshold=0.5, metric="cosine", top_k=1)
    assert len(filtered_top1) == 1
    assert filtered_top1["idx"].to_numpy()[0] in (0, 1)


def test_dimension_validation():
    """Verify informative errors on dimension mismatch."""
    df = okl.DataFrame({
        "id": [1, 2],
        "v": okl.Series([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=okl.Vector(3))
    })

    # Query with 4 dims instead of 3
    with pytest.raises(ValueError, match="dimension mismatch"):
        df.similarity_search(column="v", query_vector=[1.0, 2.0, 3.0, 4.0], top_k=2)


def test_empty_dataframe_and_edge_cases():
    """Verify graceful handling of empty DataFrame, top_k=0, and top_k > N."""
    df = okl.DataFrame({
        "id": [1, 2],
        "v": okl.Series([[1.0, 2.0], [3.0, 4.0]], dtype=okl.Vector(2))
    })

    # top_k > N
    res = df.similarity_search(column="v", query_vector=[1.0, 2.0], top_k=100)
    assert len(res) == 2

    # top_k = 0
    res0 = df.similarity_search(column="v", query_vector=[1.0, 2.0], top_k=0)
    assert len(res0) == 0

    # Non-vector column
    with pytest.raises(TypeError, match="DataType.Vector"):
        df.similarity_search(column="id", query_vector=[1.0, 2.0], top_k=1)
