from typing import Any
from openkl.sparse.matrix import csr_matrix, coo_matrix


def to_torch_sparse(csr: csr_matrix) -> Any:
    """
    Convert an OpenKL csr_matrix to a PyTorch torch.sparse_csr_tensor zero-copy.
    """
    import torch
    crow_indices = torch.from_numpy(csr.indptr.to_numpy())
    col_indices = torch.from_numpy(csr.indices.to_numpy())
    values = torch.from_numpy(csr.data.to_numpy())
    return torch.sparse_csr_tensor(crow_indices, col_indices, values, size=csr.shape)


def from_torch_sparse(tensor: Any) -> csr_matrix:
    """
    Convert a PyTorch sparse tensor (CSR or COO layout) to an OpenKL csr_matrix.
    """
    import torch
    if tensor.layout == torch.sparse_csr:
        crow = tensor.crow_indices().cpu().numpy()
        col = tensor.col_indices().cpu().numpy()
        values = tensor.values().cpu().numpy()
        return csr_matrix((values, col, crow), shape=tuple(tensor.shape))
    elif tensor.layout == torch.sparse_coo:
        coo = tensor.coalesce()
        indices = coo.indices().cpu().numpy()
        values = coo.values().cpu().numpy()
        return csr_matrix((values, (indices[0], indices[1])), shape=tuple(tensor.shape))
    else:
        raise ValueError(f"Unsupported torch sparse layout: {tensor.layout}")


def to_scipy_sparse(csr: csr_matrix) -> Any:
    """
    Convert an OpenKL csr_matrix to scipy.sparse.csr_matrix.
    """
    import scipy.sparse as sp
    return sp.csr_matrix((csr.data.to_numpy(), csr.indices.to_numpy(), csr.indptr.to_numpy()), shape=csr.shape)


def from_scipy_sparse(sp_mat: Any) -> csr_matrix:
    """
    Convert a scipy.sparse matrix to an OpenKL csr_matrix.
    """
    return csr_matrix(sp_mat)
