"""
OpenKL Vector Analytics & Search Engine (Phases 246–250).

Provides hardware-accelerated SIMD vector distance kernels, Product Quantization (PQ/IVF-PQ),
Hierarchical Navigable Small World (HNSW) graph indexing, Dense-Sparse Hybrid RAG search (BM25 + HNSW + RRF),
and Unified Vector Search Engine with dynamic mutations and metadata filtering.
"""

from typing import Union, List, Tuple, Optional, Any
from ..ndarray import NDArray
try:
    from .. import _openkl
except ImportError:
    import _openkl

# Re-export legacy AI vector components for backward compatibility
from ..ai.vector import from_vectors, VectorAccessor, VectorIndex as LegacyVectorIndex

# Metric and Algorithm Enums
DistanceMetric = _openkl.DistanceMetric
IndexAlgorithm = _openkl.IndexAlgorithm
VectorFusionMode = _openkl.VectorFusionMode

# Data structures
HNSWConfig = _openkl.HNSWConfig
VectorRAGConfig = _openkl.VectorRAGConfig
VectorRAGHit = _openkl.VectorRAGHit
IndexOptions = _openkl.IndexOptions


def _to_handle(x: Any, dtype: str = "float32", ndim: Optional[int] = None):
    if x is None:
        return None
    from ..numpy import asarray
    if isinstance(x, NDArray):
        arr = x
        if dtype and arr.dtype != dtype:
            arr = arr.astype(dtype)
    else:
        arr = asarray(x, dtype=dtype)
    if ndim == 2 and arr.ndim == 1:
        arr = arr.reshape((1, arr.shape[0]))
    return arr._handle


def _parse_metric(metric: Union[str, _openkl.DistanceMetric]) -> _openkl.DistanceMetric:
    if isinstance(metric, _openkl.DistanceMetric):
        return metric
    m = str(metric).lower().replace("_", "").replace("-", "")
    if m in ("cosine", "cos"):
        return _openkl.DistanceMetric.Cosine
    elif m in ("dot", "dotproduct", "inner", "ip"):
        return _openkl.DistanceMetric.DotProduct
    elif m in ("euclidean", "l2"):
        return _openkl.DistanceMetric.Euclidean
    elif m in ("squaredl2", "sql2", "sqeuclidean"):
        return _openkl.DistanceMetric.SquaredL2
    elif m in ("manhattan", "l1", "cityblock"):
        return _openkl.DistanceMetric.Manhattan
    raise ValueError(f"Unknown vector distance metric: {metric}")


def _parse_algo(algo: Union[str, _openkl.IndexAlgorithm]) -> _openkl.IndexAlgorithm:
    if isinstance(algo, _openkl.IndexAlgorithm):
        return algo
    a = str(algo).lower().replace("_", "").replace("-", "")
    if a in ("flat", "exact"):
        return _openkl.IndexAlgorithm.Flat
    elif a in ("ivfflat", "ivf"):
        return _openkl.IndexAlgorithm.IVFFlat
    elif a in ("ivfpq", "pq"):
        return _openkl.IndexAlgorithm.IVFPQ
    elif a in ("hnsw", "graph"):
        return _openkl.IndexAlgorithm.HNSW
    raise ValueError(f"Unknown index algorithm: {algo}")


def _parse_fusion_mode(mode: Union[str, _openkl.VectorFusionMode]) -> _openkl.VectorFusionMode:
    if isinstance(mode, _openkl.VectorFusionMode):
        return mode
    s = str(mode).lower().replace("_", "")
    if s in ("rrf", "reciprocalrankfusion"):
        return _openkl.VectorFusionMode.RRF
    elif s in ("linear", "linearcombination", "weighted"):
        return _openkl.VectorFusionMode.LinearCombination
    elif s in ("dense", "denseonly"):
        return _openkl.VectorFusionMode.DenseOnly
    elif s in ("sparse", "sparseonly", "bm25"):
        return _openkl.VectorFusionMode.SparseOnly
    return _openkl.VectorFusionMode.RRF


# =========================================================================
# Phase 246: Vector Distance Kernels & Metric Engine
# =========================================================================

def vector_distance(a: Any, b: Any, metric: Union[str, _openkl.DistanceMetric] = "cosine") -> float:
    """Compute distance between two 1D vectors."""
    ha = _to_handle(a, "float32")
    hb = _to_handle(b, "float32")
    m = _parse_metric(metric)
    return float(_openkl.compute_vector_distance(ha, hb, m))


def query_distances(query: Any, matrix: Any, metric: Union[str, _openkl.DistanceMetric] = "cosine") -> NDArray:
    """Compute 1-to-N distances from a query vector to each row in matrix."""
    hq = _to_handle(query, "float32")
    hm = _to_handle(matrix, "float32")
    m = _parse_metric(metric)
    return NDArray(_openkl.compute_query_distances(hq, hm, m))


def pairwise_distances(x: Any, y: Any, metric: Union[str, _openkl.DistanceMetric] = "cosine") -> NDArray:
    """Compute N-to-M pairwise distances between matrices X and Y."""
    hx = _to_handle(x, "float32")
    hy = _to_handle(y, "float32")
    m = _parse_metric(metric)
    return NDArray(_openkl.compute_pairwise_distances(hx, hy, m))


def batch_top_k(queries: Any, vectors: Any, k: int = 10,
                metric: Union[str, _openkl.DistanceMetric] = "cosine",
                filter_mask: Optional[Any] = None) -> Tuple[NDArray, NDArray]:
    """Return top-K indices and scores for queries [M, D] against vectors [N, D]."""
    hq = _to_handle(queries, "float32", ndim=2)
    hv = _to_handle(vectors, "float32")
    m = _parse_metric(metric)
    hm = _to_handle(filter_mask, "uint8") if filter_mask is not None else None
    res = _openkl.batch_top_k(hq, hv, int(k), m, hm)
    return NDArray(res.indices), NDArray(res.scores)


# =========================================================================
# Phase 247: Product Quantization (PQ) & Quantized Inverted File Index (IVF-PQ)
# =========================================================================

class ProductQuantizer:
    """Product Quantizer (PQ) for vector compression and Asymmetric Distance Computation."""

    def __init__(self, dim: int, num_subvectors: int, num_centroids: int = 256):
        self._pq = _openkl.ProductQuantizer(int(dim), int(num_subvectors), int(num_centroids))

    def train(self, vectors: Any, max_iters: int = 25) -> None:
        hv = _to_handle(vectors, "float32")
        self._pq.train(hv, int(max_iters))

    def encode(self, vectors: Any) -> NDArray:
        hv = _to_handle(vectors, "float32")
        return NDArray(self._pq.encode(hv))

    def decode(self, codes: Any) -> NDArray:
        hc = _to_handle(codes, "uint8")
        return NDArray(self._pq.decode(hc))

    def compute_adc_table(self, query: Any) -> NDArray:
        hq = _to_handle(query, "float32")
        return NDArray(self._pq.compute_adc_table(hq))

    def adc_distances(self, query: Any, codes: Any) -> NDArray:
        hq = _to_handle(query, "float32")
        hc = _to_handle(codes, "uint8")
        return NDArray(self._pq.adc_distances(hq, hc))

    @property
    def compression_ratio(self) -> float:
        return float(self._pq.compression_ratio())

    @property
    def centroids(self) -> NDArray:
        return NDArray(self._pq.centroids())

    @property
    def dim(self) -> int:
        return self._pq.dim

    @property
    def num_subvectors(self) -> int:
        return self._pq.num_subvectors

    @property
    def sub_dim(self) -> int:
        return self._pq.sub_dim

    @property
    def num_centroids(self) -> int:
        return self._pq.num_centroids

    @property
    def is_trained(self) -> bool:
        return self._pq.is_trained()


class IVFPQIndex:
    """Inverted File Product Quantization (IVF-PQ) Index."""

    def __init__(self, dim: int, nlist: int = 16, num_subvectors: int = 8,
                 metric: Union[str, _openkl.DistanceMetric] = "squared_l2"):
        met = _parse_metric(metric)
        self._idx = _openkl.IVFPQIndex(int(dim), int(nlist), int(num_subvectors), met)

    def build(self, vectors: Any, max_iters: int = 20) -> None:
        hv = _to_handle(vectors, "float32")
        self._idx.build(hv, int(max_iters))

    def search(self, queries: Any, k: int = 10, nprobe: int = 4,
               filter_mask: Optional[Any] = None) -> Tuple[NDArray, NDArray]:
        hq = _to_handle(queries, "float32", ndim=2)
        hm = _to_handle(filter_mask, "uint8") if filter_mask is not None else None
        res = self._idx.search(hq, int(k), int(nprobe), hm)
        return NDArray(res.indices), NDArray(res.scores)

    @property
    def size(self) -> int:
        return self._idx.size

    @property
    def dim(self) -> int:
        return self._idx.dim

    @property
    def nlist(self) -> int:
        return self._idx.nlist

    @property
    def num_subvectors(self) -> int:
        return self._idx.num_subvectors

    @property
    def compression_ratio(self) -> float:
        return float(self._idx.compression_ratio())

    @property
    def metric(self) -> _openkl.DistanceMetric:
        return self._idx.metric


# =========================================================================
# Phase 248: Hierarchical Navigable Small World (HNSW)
# =========================================================================

class HNSWIndex:
    """Hierarchical Navigable Small World (HNSW) Graph Index."""

    def __init__(self, dim: int, metric: Union[str, _openkl.DistanceMetric] = "cosine",
                 m: int = 16, m0: int = 32, ef_construction: int = 64, ef_search: int = 32,
                 random_seed: int = 42, config: Optional[HNSWConfig] = None):
        met = _parse_metric(metric)
        if config is None:
            cfg = HNSWConfig()
            cfg.metric = met
            cfg.M = int(m)
            cfg.M0 = int(m0)
            cfg.ef_construction = int(ef_construction)
            cfg.ef_search = int(ef_search)
            cfg.random_seed = int(random_seed)
            self._idx = _openkl.HNSWIndex(int(dim), cfg)
        else:
            self._idx = _openkl.HNSWIndex(int(dim), config)

    def build(self, vectors: Any) -> None:
        hv = _to_handle(vectors, "float32")
        self._idx.build(hv)

    def add(self, vector: Any, id: int = -1) -> int:
        hv = _to_handle(vector, "float32")
        return int(self._idx.add(hv, int(id)))

    def add_batch(self, vectors: Any) -> None:
        hv = _to_handle(vectors, "float32")
        self._idx.add_batch(hv)

    def search(self, queries: Any, k: int = 10, ef: int = -1,
               filter_mask: Optional[Any] = None) -> Tuple[NDArray, NDArray]:
        hq = _to_handle(queries, "float32", ndim=2)
        hm = _to_handle(filter_mask, "uint8") if filter_mask is not None else None
        res = self._idx.search(hq, int(k), int(ef), hm)
        return NDArray(res.indices), NDArray(res.scores)

    @property
    def size(self) -> int:
        return self._idx.size

    @property
    def dim(self) -> int:
        return self._idx.dim

    @property
    def max_level(self) -> int:
        return self._idx.max_level

    @property
    def entry_point(self) -> int:
        return self._idx.entry_point

    @property
    def metric(self) -> _openkl.DistanceMetric:
        return self._idx.metric


# =========================================================================
# Phase 249: Hybrid Dense-Sparse RAG Search (BM25 + HNSW + RRF)
# =========================================================================

class BM25Index:
    """BM25 Lexical Inverted Index."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self._idx = _openkl.VectorBM25Index(float(k1), float(b))

    def build(self, corpus: List[str]) -> None:
        self._idx.build(corpus)

    def add_document(self, doc_id: int, text: str) -> None:
        self._idx.add_document(int(doc_id), str(text))

    def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        return self._idx.search(str(query), int(top_k))

    @property
    def num_documents(self) -> int:
        return self._idx.num_documents

    @property
    def avg_doc_len(self) -> float:
        return float(self._idx.avg_doc_len)

    @property
    def vocab_size(self) -> int:
        return self._idx.vocab_size

    @staticmethod
    def tokenize(text: str) -> List[str]:
        return _openkl.VectorBM25Index.tokenize(str(text))


class HybridRAGIndex:
    """Dense-Sparse Hybrid RAG Index combining BM25 lexical search with HNSW vector search."""

    def __init__(self, dim: int, bm25_k1: float = 1.5, bm25_b: float = 0.75,
                 mode: Union[str, _openkl.VectorFusionMode] = "rrf",
                 alpha: float = 0.5, rrf_k: float = 60.0, candidate_pool: int = 64,
                 metric: Union[str, _openkl.DistanceMetric] = "cosine",
                 config: Optional[VectorRAGConfig] = None):
        met = _parse_metric(metric)
        if config is None:
            cfg = VectorRAGConfig()
            cfg.bm25_k1 = float(bm25_k1)
            cfg.bm25_b = float(bm25_b)
            cfg.mode = _parse_fusion_mode(mode)
            cfg.alpha = float(alpha)
            cfg.rrf_k = float(rrf_k)
            cfg.candidate_pool = int(candidate_pool)
            cfg.metric = met
            self._idx = _openkl.VectorHybridRAGIndex(int(dim), cfg)
        else:
            self._idx = _openkl.VectorHybridRAGIndex(int(dim), config)

    def build(self, documents: List[str], vectors: Any) -> None:
        hv = _to_handle(vectors, "float32")
        self._idx.build(documents, hv)

    def add(self, doc_id: int, text: str, vector: Any) -> None:
        hv = _to_handle(vector, "float32")
        self._idx.add(int(doc_id), str(text), hv)

    def search(self, query_text: str, query_vector: Any, k: int = 10,
               mode: Optional[Union[str, _openkl.VectorFusionMode]] = None,
               alpha: float = 0.5, rrf_k: float = 60.0, candidate_pool: int = 64,
               filter_mask: Optional[Any] = None) -> List[VectorRAGHit]:
        hv = _to_handle(query_vector, "float32")
        f_mode = _parse_fusion_mode(mode) if mode is not None else _openkl.VectorFusionMode.RRF
        hm = _to_handle(filter_mask, "uint8") if filter_mask is not None else None
        return self._idx.search(str(query_text), hv, int(k), f_mode, float(alpha),
                                float(rrf_k), int(candidate_pool), hm)

    @property
    def size(self) -> int:
        return self._idx.size

    @property
    def dim(self) -> int:
        return self._idx.dim


# =========================================================================
# Phase 250: Unified Vector Search Engine
# =========================================================================

class UnifiedVectorIndex:
    """Unified Vector Search Engine supporting Flat, IVFFlat, IVFPQ, and HNSW backends."""

    def __init__(self, dim: int, algorithm: Union[str, _openkl.IndexAlgorithm] = "hnsw",
                 metric: Union[str, _openkl.DistanceMetric] = "cosine",
                 nlist: int = 16, nprobe: int = 4, num_subvectors: int = 8,
                 m: int = 16, ef_construction: int = 64, ef_search: int = 32,
                 options: Optional[IndexOptions] = None):
        if options is None:
            opts = IndexOptions()
            opts.algorithm = _parse_algo(algorithm)
            opts.metric = _parse_metric(metric)
            opts.nlist = int(nlist)
            opts.nprobe = int(nprobe)
            opts.num_subvectors = int(num_subvectors)
            opts.M = int(m)
            opts.ef_construction = int(ef_construction)
            opts.ef_search = int(ef_search)
            self._idx = _openkl.UnifiedVectorIndex(int(dim), opts)
        else:
            self._idx = _openkl.UnifiedVectorIndex(int(dim), options)

    def build(self, vectors: Any) -> None:
        hv = _to_handle(vectors, "float32")
        self._idx.build(hv)

    def add(self, vector: Any, id: int = -1) -> int:
        hv = _to_handle(vector, "float32")
        return int(self._idx.add(hv, int(id)))

    def add_batch(self, vectors: Any) -> None:
        hv = _to_handle(vectors, "float32")
        self._idx.add_batch(hv)

    def remove(self, id: int) -> None:
        self._idx.remove(int(id))

    def search(self, queries: Any, k: int = 10,
               filter_mask: Optional[Any] = None) -> Tuple[NDArray, NDArray]:
        hq = _to_handle(queries, "float32", ndim=2)
        hm = _to_handle(filter_mask, "uint8") if filter_mask is not None else None
        res = self._idx.search(hq, int(k), hm)
        return NDArray(res.indices), NDArray(res.scores)

    @property
    def size(self) -> int:
        return self._idx.size

    @property
    def dim(self) -> int:
        return self._idx.dim

    @property
    def algorithm(self) -> _openkl.IndexAlgorithm:
        return self._idx.algorithm

    @property
    def metric(self) -> _openkl.DistanceMetric:
        return self._idx.metric


__all__ = [
    # Metrics and algorithms
    "DistanceMetric",
    "IndexAlgorithm",
    "VectorFusionMode",
    "HNSWConfig",
    "VectorRAGConfig",
    "VectorRAGHit",
    "IndexOptions",
    # Functions
    "vector_distance",
    "query_distances",
    "pairwise_distances",
    "batch_top_k",
    # Classes
    "ProductQuantizer",
    "IVFPQIndex",
    "HNSWIndex",
    "BM25Index",
    "HybridRAGIndex",
    "UnifiedVectorIndex",
    # Backward compatibility
    "from_vectors",
    "VectorAccessor",
    "LegacyVectorIndex",
]
