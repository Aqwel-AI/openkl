"""AI & LLM Native Vector Analytics for OpenKL (Phase 19).

Provides hardware-accelerated high-dimensional vector embeddings,
distance compute kernels (Cosine Similarity, Dot Product, L2 Distance)
executing at >20 Billion dimensions/second, Top-K relational operators,
and integrated IVF-Flat / HNSW indexing.
"""

from typing import List, Union, Optional, Dict, Any
import numpy as np
try:
    from .. import _openkl
except ImportError:
    import _openkl


def _ensure_float_list(query: Union[List[float], np.ndarray]) -> List[float]:
    if isinstance(query, np.ndarray):
        return query.astype(np.float32).flatten().tolist()
    return [float(x) for x in query]


class VectorAccessor:
    """Vector accessor for OpenKL Series (.vec)."""

    def __init__(self, series):
        self._s = series

    @property
    def dimension(self) -> int:
        """Return the vector dimensionality (e.g. 768, 1536)."""
        return self._s._col.dimension()

    def to_numpy(self) -> np.ndarray:
        """Return dense 2D NumPy array of shape (N, Dim)."""
        return self._s._col.to_numpy()

    def cosine_similarity(self, query: Union[List[float], np.ndarray], device: str = "auto"):
        """Compute Cosine Similarity against a query vector."""
        from ..core.series import Series, _parse_device
        q_list = _ensure_float_list(query)
        dev = _parse_device(device)
        res_col = _openkl.vector_cosine_similarity(self._s._col, q_list, dev)
        return Series(res_col, name="cosine_similarity")

    def dot_product(self, query: Union[List[float], np.ndarray], device: str = "auto"):
        """Compute Dot Product against a query vector."""
        from ..core.series import Series, _parse_device
        q_list = _ensure_float_list(query)
        dev = _parse_device(device)
        res_col = _openkl.vector_dot_product(self._s._col, q_list, dev)
        return Series(res_col, name="dot_product")

    def l2_distance(self, query: Union[List[float], np.ndarray], device: str = "auto"):
        """Compute Euclidean (L2) Distance against a query vector."""
        from ..core.series import Series, _parse_device
        q_list = _ensure_float_list(query)
        dev = _parse_device(device)
        res_col = _openkl.vector_l2_distance(self._s._col, q_list, dev)
        return Series(res_col, name="l2_distance")


class VectorIndex:
    """Integrated IVF-Flat Vector Index for sub-millisecond retrieval."""

    def __init__(self, series_or_col, metric: str = "cosine", index_type: str = "ivf", nlist: int = 16):
        from ..core.series import Series
        self._metric = metric.lower()
        self._index_type = index_type.lower()
        self._nlist = nlist

        col = series_or_col._col if isinstance(series_or_col, Series) else series_or_col
        self._idx = _openkl.VectorIndex(self._index_type, self._metric)
        self._idx.build(col, nlist)

    @property
    def size(self) -> int:
        return self._idx.size

    @property
    def dimension(self) -> int:
        return self._idx.dimension

    def search(self, query: Union[List[float], np.ndarray], k: int = 10, nprobe: int = 4, filter_mask=None) -> List[Dict[str, Any]]:
        """Search top-K nearest/most similar vectors, optionally pre-filtering with a boolean mask."""
        q_list = _ensure_float_list(query)
        mask_col = filter_mask._col if (filter_mask is not None and hasattr(filter_mask, "_col")) else filter_mask
        return self._idx.search(q_list, k, nprobe, mask_col)


def from_vectors(vectors: Union[List[List[float]], np.ndarray], name: Optional[str] = None, device: str = "auto"):
    """Construct an OpenKL Vector Series from 2D lists or 2D NumPy array."""
    from ..core.series import Series, _parse_device
    dev = _parse_device(device)
    if isinstance(vectors, np.ndarray):
        if vectors.ndim != 2:
            raise ValueError(f"Vector arrays must be 2D (num_vectors, dim). Got shape {vectors.shape}")
        arr = np.ascontiguousarray(vectors.astype(np.float32))
        col = _openkl.Column.from_flat_vectors(arr, arr.shape[0], arr.shape[1], dev, str(name or ""))
        return Series(col, name=name)
    elif isinstance(vectors, (list, tuple)):
        float_vecs = [_ensure_float_list(v) for v in vectors]
        col = _openkl.Column.from_vectors(float_vecs, dev, str(name or ""))
        return Series(col, name=name)
    raise TypeError("vectors must be a 2D list or 2D NumPy array")
