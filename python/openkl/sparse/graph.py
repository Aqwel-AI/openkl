from typing import Optional, Union, Any
from openkl.ndarray import NDArray
from openkl.sparse.matrix import csr_matrix, _as_ndarray
from openkl._openkl import (
    sparse_graph_laplacian as _sparse_graph_laplacian,
    sparse_gcn_norm as _sparse_gcn_norm,
    sparse_adjacency_from_edges as _sparse_adjacency_from_edges
)
import numpy as np


def laplacian(adj: csr_matrix, normed: bool = True) -> csr_matrix:
    """
    Compute the Graph Laplacian matrix L.
    """
    if not isinstance(adj, csr_matrix):
        adj = csr_matrix(adj)
    return csr_matrix(_sparse_graph_laplacian(adj._handle, bool(normed)))


def gcn_norm(adj: csr_matrix, add_self_loops: bool = True) -> csr_matrix:
    """
    Compute Kipf & Welling GCN normalized adjacency matrix.
    """
    if not isinstance(adj, csr_matrix):
        adj = csr_matrix(adj)
    return csr_matrix(_sparse_gcn_norm(adj._handle, bool(add_self_loops)))


def from_edges(src: Union[NDArray, np.ndarray, list],
               dst: Union[NDArray, np.ndarray, list],
               weights: Optional[Union[NDArray, np.ndarray, list]] = None,
               num_nodes: int = -1,
               symmetric: bool = False) -> csr_matrix:
    """
    Construct a CSR adjacency matrix directly from edge arrays.
    """
    s_arr = _as_ndarray(src, dtype="int64")
    d_arr = _as_ndarray(dst, dtype="int64")
    w_handle = _as_ndarray(weights)._handle if weights is not None else None

    return csr_matrix(_sparse_adjacency_from_edges(s_arr._handle, d_arr._handle, w_handle, num_nodes, symmetric))
