"""
openkl.numpy.linalg: Hardware-Accelerated Linear Algebra Engine.
Written from scratch in C++20 with hardware BLAS (Apple Accelerate / MPS, cuBLAS)
and zero runtime dependency on NumPy.
"""

from typing import Any, Tuple, Optional, Union, List
from ..ndarray import NDArray
from . import asarray

def _get_handle(arr: Any) -> Any:
    return asarray(arr)._handle

def matmul(a: Any, b: Any) -> NDArray:
    from .. import _openkl
    return NDArray(_openkl.linalg_matmul(_get_handle(a), _get_handle(b)))

def dot(a: Any, b: Any) -> NDArray:
    from .. import _openkl
    return NDArray(_openkl.linalg_dot(_get_handle(a), _get_handle(b)))

def bmm(a: Any, b: Any) -> NDArray:
    from .. import _openkl
    return NDArray(_openkl.linalg_bmm(_get_handle(a), _get_handle(b)))

def cholesky(a: Any, upper: bool = False) -> NDArray:
    """
    Phase 123: Cholesky decomposition of symmetric/Hermitian positive-definite matrix.
    """
    from .. import _openkl
    return NDArray(_openkl.linalg_cholesky(_get_handle(a), upper))

def lu(a: Any) -> Tuple[NDArray, NDArray, NDArray]:
    """
    Phase 123: LU decomposition with partial pivoting. Returns (P, L, U).
    """
    from .. import _openkl
    p, l, u = _openkl.linalg_lu(_get_handle(a))
    return NDArray(p), NDArray(l), NDArray(u)

def svd(a: Any, full_matrices: bool = True, compute_uv: bool = True) -> Union[NDArray, Tuple[NDArray, NDArray, NDArray]]:
    """
    Phase 124: Singular Value Decomposition. Returns (U, S, Vh) or just S.
    """
    from .. import _openkl
    u, s, vh = _openkl.linalg_svd(_get_handle(a), full_matrices, compute_uv)
    if not compute_uv:
        return NDArray(s)
    return NDArray(u), NDArray(s), NDArray(vh)

def qr(a: Any, mode: str = "reduced") -> Tuple[NDArray, NDArray]:
    """
    Phase 125: QR decomposition of a matrix. Returns (Q, R).
    """
    from .. import _openkl
    q, r = _openkl.linalg_qr(_get_handle(a), mode)
    return NDArray(q), NDArray(r)

def eigh(a: Any, UPLO: str = "L") -> Tuple[NDArray, NDArray]:
    """
    Phase 126: Return the eigenvalues and eigenvectors of a complex Hermitian (conjugate symmetric)
    or a real symmetric matrix. Returns (w, v).
    """
    from .. import _openkl
    w, v = _openkl.linalg_eigh(_get_handle(a), UPLO)
    return NDArray(w), NDArray(v)

def eig(a: Any) -> Tuple[NDArray, NDArray]:
    """
    Phase 126: Compute the eigenvalues and right eigenvectors of a square array.
    """
    from .. import _openkl
    w, v = _openkl.linalg_eig(_get_handle(a))
    return NDArray(w), NDArray(v)

def inv(a: Any) -> NDArray:
    """
    Phase 127: Compute the (multiplicative) inverse of a matrix.
    """
    from .. import _openkl
    return NDArray(_openkl.linalg_inv(_get_handle(a)))

def pinv(a: Any, rcond: float = 1e-15) -> NDArray:
    """
    Phase 127: Compute the (Moore-Penrose) pseudo-inverse of a matrix.
    """
    from .. import _openkl
    return NDArray(_openkl.linalg_pinv(_get_handle(a), float(rcond)))

def det(a: Any) -> float:
    """
    Phase 127: Compute the determinant of an array.
    """
    from .. import _openkl
    return _openkl.linalg_det(_get_handle(a))

def matrix_rank(a: Any, tol: Optional[float] = None) -> int:
    """
    Phase 127: Return matrix rank of array using SVD method.
    """
    from .. import _openkl
    return _openkl.linalg_matrix_rank(_get_handle(a), float(tol) if tol is not None else -1.0)

def cond(x: Any, p: Optional[Any] = None) -> float:
    """
    Phase 127: Compute the condition number of a matrix.
    """
    from .. import _openkl
    return _openkl.linalg_cond(_get_handle(x), str(p) if p is not None else "2")

def solve(a: Any, b: Any) -> NDArray:
    """
    Phase 128: Solve a linear matrix equation, or system of linear scalar equations.
    """
    from .. import _openkl
    return NDArray(_openkl.linalg_solve(_get_handle(a), _get_handle(b)))

def lstsq(a: Any, b: Any, rcond: Optional[float] = None) -> Tuple[NDArray, NDArray, int, NDArray]:
    """
    Phase 128: Return the least-squares solution to a linear matrix equation.
    Returns (x, residuals, rank, s).
    """
    from .. import _openkl
    rc = float(rcond) if rcond is not None else -1.0
    x, residuals, rank, s = _openkl.linalg_lstsq(_get_handle(a), _get_handle(b), rc)
    return NDArray(x), NDArray(residuals), rank, NDArray(s)

def norm(x: Any, ord: Optional[Any] = None, axis: Optional[Union[int, Tuple[int, ...]]] = None, keepdims: bool = False) -> NDArray:
    """
    Phase 130: Matrix or vector norm.
    """
    from .. import _openkl
    ord_str = str(ord).lower() if ord is not None else "fro"
    axes = [axis] if isinstance(axis, int) else (list(axis) if axis is not None else [])
    return NDArray(_openkl.linalg_norm(_get_handle(x), ord_str, axes, keepdims))

__all__ = [
    "matmul",
    "dot",
    "bmm",
    "cholesky",
    "lu",
    "svd",
    "qr",
    "eigh",
    "eig",
    "inv",
    "pinv",
    "det",
    "matrix_rank",
    "cond",
    "solve",
    "lstsq",
    "norm"
]
