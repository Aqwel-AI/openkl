from typing import Optional, Tuple, Dict, Any, Union
from openkl.ndarray import NDArray
from openkl.sparse.matrix import csr_matrix, bsr_matrix, _as_ndarray
from openkl._openkl import (
    sparse_spmv as _sparse_spmv,
    sparse_spmm as _sparse_spmm,
    sparse_spgemm as _sparse_spgemm,
    sparse_solve_cg as _sparse_solve_cg,
    sparse_solve_bicgstab as _sparse_solve_bicgstab,
)
import numpy as np


def spmv(A: csr_matrix, x: Union[NDArray, np.ndarray, list]) -> NDArray:
    """Sparse-Vector dot product y = A * x."""
    if not isinstance(A, csr_matrix):
        A = csr_matrix(A)
    x_arr = _as_ndarray(x)
    return NDArray(_sparse_spmv(A._handle, x_arr._handle))


def spmm(A: csr_matrix, B: Union[NDArray, np.ndarray, list]) -> NDArray:
    """Sparse-Dense matrix multiplication C = A * B."""
    if not isinstance(A, csr_matrix):
        A = csr_matrix(A)
    b_arr = _as_ndarray(B)
    return NDArray(_sparse_spmm(A._handle, b_arr._handle))


def spgemm(A: csr_matrix, B: csr_matrix) -> csr_matrix:
    """Sparse-Sparse matrix multiplication C = A * B."""
    if not isinstance(A, csr_matrix):
        A = csr_matrix(A)
    if not isinstance(B, csr_matrix):
        B = csr_matrix(B)
    return csr_matrix(_sparse_spgemm(A._handle, B._handle))


def cg(A: csr_matrix,
       b: Union[NDArray, np.ndarray, list],
       x0: Optional[Union[NDArray, np.ndarray]] = None,
       tol: float = 1e-6,
       maxiter: int = 1000,
       M: Optional[str] = None) -> Tuple[NDArray, int]:
    """
    Conjugate Gradient (CG) iterative linear solver for symmetric positive-definite systems A * x = b.
    """
    if not isinstance(A, csr_matrix):
        A = csr_matrix(A)
    b_arr = _as_ndarray(b)
    x0_handle = _as_ndarray(x0)._handle if x0 is not None else None
    precond_str = "jacobi" if M == "jacobi" else "none"

    res = _sparse_solve_cg(A._handle, b_arr._handle, x0_handle, tol, maxiter, precond_str)
    info = 0 if res["converged"] else res["iterations"]
    return NDArray(res["x"]), info


def bicgstab(A: csr_matrix,
             b: Union[NDArray, np.ndarray, list],
             x0: Optional[Union[NDArray, np.ndarray]] = None,
             tol: float = 1e-6,
             maxiter: int = 1000,
             M: Optional[str] = None) -> Tuple[NDArray, int]:
    """
    Biconjugate Gradient Stabilized (BiCGSTAB) iterative solver for general sparse systems A * x = b.
    """
    if not isinstance(A, csr_matrix):
        A = csr_matrix(A)
    b_arr = _as_ndarray(b)
    x0_handle = _as_ndarray(x0)._handle if x0 is not None else None
    precond_str = "jacobi" if M == "jacobi" else "none"

    res = _sparse_solve_bicgstab(A._handle, b_arr._handle, x0_handle, tol, maxiter, precond_str)
    info = 0 if res["converged"] else res["iterations"]
    return NDArray(res["x"]), info
