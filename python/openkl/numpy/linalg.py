"""
Native linear algebra with macOS Accelerate or optional LP64 system LAPACK.
Use has_lapack() to check decomposition availability in the installed build.
"""

from typing import Any, Tuple, Optional, Union, List
from ..ndarray import NDArray
from . import asarray

def _get_handle(arr: Any) -> Any:
    return asarray(arr)._handle

def has_lapack() -> bool:
    """Whether this installed build has a native LAPACK decomposition backend."""
    from .. import _openkl
    return _openkl.linalg_has_lapack()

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
    Compute eigenpairs of a real symmetric matrix.
    General nonsymmetric inputs raise ValueError; use eigh for triangle selection.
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

# =============================================================================
# Track B: Hardware Tensor Core & Matrix Co-Processing (Phases 171–180)
# =============================================================================

def amx_is_available() -> bool:
    """Phase 171: Check if Apple Matrix Coprocessor (AMX) hardware is available."""
    from .. import _openkl
    return _openkl.linalg_amx_is_available()

def amx_matmul(a: Any, b: Any) -> NDArray:
    """Phase 171: High-throughput matrix multiply via Apple AMX / Accelerate coprocessor."""
    from .. import _openkl
    return NDArray(_openkl.linalg_amx_matmul(_get_handle(a), _get_handle(b)))

def wmma_is_available() -> bool:
    """Phase 172: Check if NVIDIA CUDA WMMA Tensor Core acceleration is available."""
    from .. import _openkl
    return _openkl.linalg_wmma_is_available()

def wmma_gemm(a: Any, b: Any) -> NDArray:
    """Phase 172: Warp Matrix Multiply-Accumulate (WMMA) 16x16x16 tile GEMM."""
    from .. import _openkl
    return NDArray(_openkl.linalg_wmma_gemm(_get_handle(a), _get_handle(b)))

def fma_gemm(a: Any, b: Any) -> NDArray:
    """Phase 173: Fused Multiply-Add (FMA) register-tiled CPU GEMM."""
    from .. import _openkl
    return NDArray(_openkl.linalg_fma_gemm(_get_handle(a), _get_handle(b)))

def morton_gemm(a: Any, b: Any, leaf_threshold: int = 64) -> NDArray:
    """Phase 174: Cache-Oblivious Morton (Z-order space filling curve) recursive GEMM."""
    from .. import _openkl
    return NDArray(_openkl.linalg_morton_gemm(_get_handle(a), _get_handle(b), leaf_threshold))

def q_gemm(a: Any, b: Any, scale_a: float = 1.0, scale_b: float = 1.0, bias: Optional[Any] = None) -> NDArray:
    """Phase 175: Quantized GEMM (Q-GEMM) with 8-bit integer dot products and INT32 accumulation."""
    from .. import _openkl
    bias_h = _get_handle(bias) if bias is not None else None
    return NDArray(_openkl.linalg_q_gemm(_get_handle(a), _get_handle(b), float(scale_a), float(scale_b), bias_h))

def async_double_buffered_gemm(a: Any, b: Any, num_buffers: int = 2) -> NDArray:
    """Phase 176: Asynchronous double-buffered pipelined GEMM overlapping memory and compute."""
    from .. import _openkl
    return NDArray(_openkl.linalg_async_double_buffered_gemm(_get_handle(a), _get_handle(b), num_buffers))

def randomized_svd(a: Any, k: int, n_iter: int = 2, seed: int = 42) -> Tuple[NDArray, NDArray, NDArray]:
    """Phase 177: Batched Randomized SVD for high-dimensional low-rank feature approximation. Returns (U, S, Vh)."""
    from .. import _openkl
    u, s, vh = _openkl.linalg_randomized_svd(_get_handle(a), int(k), int(n_iter), int(seed))
    return NDArray(u), NDArray(s), NDArray(vh)

def fast_pca(a: Any, n_components: int, n_iter: int = 2, seed: int = 42) -> Tuple[NDArray, NDArray]:
    """Phase 177: Fast PCA via Randomized SVD. Returns (components, explained_variance)."""
    from .. import _openkl
    comp, ev = _openkl.linalg_fast_pca(_get_handle(a), int(n_components), int(n_iter), int(seed))
    return NDArray(comp), NDArray(ev)

def im2col(x: Any, kernel_size: Union[int, Tuple[int, int]], stride: Union[int, Tuple[int, int]] = 1, padding: Union[int, Tuple[int, int]] = 0) -> NDArray:
    """Phase 178: Image-to-column reshaping engine for 2D convolutions."""
    from .. import _openkl
    kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
    sh, sw = (stride, stride) if isinstance(stride, int) else stride
    ph, pw = (padding, padding) if isinstance(padding, int) else padding
    return NDArray(_openkl.linalg_im2col(_get_handle(x), kh, kw, sh, sw, ph, pw))

def col2im(cols: Any, output_shape: Tuple[int, ...], kernel_size: Union[int, Tuple[int, int]], stride: Union[int, Tuple[int, int]] = 1, padding: Union[int, Tuple[int, int]] = 0) -> NDArray:
    """Phase 178: Column-to-image gradient/overlap accumulation for 2D convolutions."""
    from .. import _openkl
    kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else kernel_size
    sh, sw = (stride, stride) if isinstance(stride, int) else stride
    ph, pw = (padding, padding) if isinstance(padding, int) else padding
    return NDArray(_openkl.linalg_col2im(_get_handle(cols), list(output_shape), kh, kw, sh, sw, ph, pw))

def tensordot(a: Any, b: Any, axes: Any = 2) -> NDArray:
    """Phase 179: Arbitrary rank tensor contraction along specified axes."""
    from .. import _openkl
    if isinstance(axes, int):
        return NDArray(_openkl.linalg_tensordot_axes(_get_handle(a), _get_handle(b), axes))
    elif isinstance(axes, (tuple, list)) and len(axes) == 2:
        ax_a = list(axes[0]) if isinstance(axes[0], (list, tuple)) else [axes[0]]
        ax_b = list(axes[1]) if isinstance(axes[1], (list, tuple)) else [axes[1]]
        return NDArray(_openkl.linalg_tensordot(_get_handle(a), _get_handle(b), ax_a, ax_b))
    else:
        raise ValueError("tensordot: axes must be integer or pair of sequences")

def matmul_act(a: Any, b: Any, bias: Optional[Any] = None, activation: str = "identity", alpha: float = 0.01) -> NDArray:
    """Phase 180: Fused epilogue GEMM with bias addition and non-linear activation (ReLU, GELU, SiLU, Sigmoid, Tanh, LeakyReLU)."""
    from .. import _openkl
    bias_h = _get_handle(bias) if bias is not None else None
    return NDArray(_openkl.linalg_matmul_act(_get_handle(a), _get_handle(b), bias_h, activation, float(alpha)))

__all__ = [
    "has_lapack",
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
    "norm",
    "amx_is_available",
    "amx_matmul",
    "wmma_is_available",
    "wmma_gemm",
    "fma_gemm",
    "morton_gemm",
    "q_gemm",
    "async_double_buffered_gemm",
    "randomized_svd",
    "fast_pca",
    "im2col",
    "col2im",
    "tensordot",
    "matmul_act",
]

