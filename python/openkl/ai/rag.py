"""
OpenKL Real-Time Vector Similarity Search & GPU Hybrid RAG Indexing (openkl.rag).

Unifies dense vector embeddings with sparse BM25 lexical ranking, Reciprocal Rank Fusion (RRF),
weighted linear combination, and pushed-down relational metadata filtering.
"""

from typing import List, Optional, Union, Sequence, Dict, Any
from .. import _openkl

# Re-export C++ primitives
HybridFusionMode = _openkl.HybridFusionMode
BM25Config = _openkl.BM25Config
HybridSearchConfig = _openkl.HybridSearchConfig
RAGSearchResult = _openkl.RAGSearchResult
BM25Index = _openkl.BM25Index
HybridRAGIndex = _openkl.HybridRAGIndex
fuse_rrf = _openkl.fuse_rrf
fuse_linear = _openkl.fuse_linear


def bm25(corpus: Sequence[str],
         query: str,
         top_k: int = 10,
         k1: float = 1.5,
         b: float = 0.75) -> List[tuple]:
    """Perform quick BM25 lexical search over a text corpus.
    
    Returns a list of (doc_index, bm25_score) tuples sorted descending.
    """
    idx = BM25Index(k1, b)
    idx.build_corpus(list(corpus))
    return idx.search(query, top_k)


class RAGAccessor:
    """DataFrame accessor for hybrid RAG retrieval and indexing (`df.rag`)."""

    def __init__(self, df):
        self._df = df
        rag_idx = df.__dict__.get("_rag_index")
        self._rag_idx = rag_idx

    @property
    def is_indexed(self) -> bool:
        """Check if a HybridRAGIndex is built and attached to this DataFrame."""
        return self._rag_idx is not None

    @property
    def index(self) -> Optional[HybridRAGIndex]:
        """Return the underlying C++ HybridRAGIndex instance."""
        return self._rag_idx

    @property
    def dimension(self) -> int:
        """Return the dimension of dense vector embeddings."""
        if self._rag_idx is None:
            raise ValueError("No RAG index built. Call df.rag.build_index() first.")
        return self._rag_idx.dimension

    @property
    def size(self) -> int:
        """Return the number of documents in the RAG index."""
        if self._rag_idx is None:
            return 0
        return self._rag_idx.size

    def build_index(self,
                    vector_col: str,
                    text_col: str,
                    id_col: Optional[str] = None,
                    k1: float = 1.5,
                    b: float = 0.75,
                    metric: str = "cosine") -> HybridRAGIndex:
        """Build and attach a Hybrid RAG index covering dense vectors and sparse text."""
        idx = HybridRAGIndex()
        id_name = id_col if id_col is not None else ""
        idx.build(self._df._tbl, vector_col, text_col, id_name, k1, b, metric)
        self._df.__dict__["_rag_index"] = idx
        self._rag_idx = idx
        return idx

    def hybrid_search(self,
                      query_vec: Sequence[float],
                      query_text: str,
                      k: int = 10,
                      mode: str = "rrf",
                      alpha: float = 0.5,
                      rrf_k: float = 60.0,
                      candidate_pool: int = 100,
                      filter_mask: Optional[Any] = None,
                      metadata_cols: Optional[List[str]] = None):
        """Execute hybrid dense + sparse search and return results as a DataFrame."""
        if self._rag_idx is None:
            raise ValueError("No RAG index built. Call df.rag.build_index() first.")

        mask_col = None
        if filter_mask is not None:
            if hasattr(filter_mask, "_col"):
                mask_col = filter_mask._col
            else:
                mask_col = filter_mask

        q_vec = [float(x) for x in query_vec]
        results = self._rag_idx.search(
            q_vec, query_text, k, mode, float(alpha), float(rrf_k), int(candidate_pool), mask_col
        )

        cols = metadata_cols if metadata_cols is not None else []
        res_tbl = self._rag_idx.search_to_table(results, cols)
        from ..core.dataframe import DataFrame
        return DataFrame(res_tbl)

    def search_dense(self,
                     query_vec: Sequence[float],
                     k: int = 10,
                     filter_mask: Optional[Any] = None,
                     metadata_cols: Optional[List[str]] = None):
        """Execute dense vector search and return results as a DataFrame."""
        if self._rag_idx is None:
            raise ValueError("No RAG index built. Call df.rag.build_index() first.")

        mask_col = None
        if filter_mask is not None:
            if hasattr(filter_mask, "_col"):
                mask_col = filter_mask._col
            else:
                mask_col = filter_mask

        q_vec = [float(x) for x in query_vec]
        results = self._rag_idx.search_dense(q_vec, k, mask_col)

        cols = metadata_cols if metadata_cols is not None else []
        res_tbl = self._rag_idx.search_to_table(results, cols)
        from ..core.dataframe import DataFrame
        return DataFrame(res_tbl)

    def search_sparse(self,
                      query_text: str,
                      k: int = 10,
                      filter_mask: Optional[Any] = None,
                      metadata_cols: Optional[List[str]] = None):
        """Execute BM25 lexical search and return results as a DataFrame."""
        if self._rag_idx is None:
            raise ValueError("No RAG index built. Call df.rag.build_index() first.")

        mask_col = None
        if filter_mask is not None:
            if hasattr(filter_mask, "_col"):
                mask_col = filter_mask._col
            else:
                mask_col = filter_mask

        results = self._rag_idx.search_sparse(query_text, k, mask_col)

        cols = metadata_cols if metadata_cols is not None else []
        res_tbl = self._rag_idx.search_to_table(results, cols)
        from ..core.dataframe import DataFrame
        return DataFrame(res_tbl)
