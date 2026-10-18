"""
OpenKL WebAssembly 2.0 SIMD128 Vector Engine (Phase 226).
High-throughput 128-bit vector arithmetic, horizontal reductions, and micro-kernel GEMM.
"""

from typing import Union, Optional
import openkl._openkl as _C
from openkl.ndarray import NDArray


def _ensure_ndarray(arr: Union[NDArray, object]) -> _C._NDArray:
    if isinstance(arr, NDArray):
        if arr.dtype != "float32":
            return arr.astype("float32")._handle
        return arr._handle
    if hasattr(arr, "_handle"):
        return arr._handle
    from openkl.numpy import array
    return array(arr, dtype="float32")._handle


def add(a: Union[NDArray, object], b: Union[NDArray, object]) -> NDArray:
    """Vectorized SIMD128 addition: out = a + b."""
    ca = _ensure_ndarray(a)
    cb = _ensure_ndarray(b)
    res_c = _C.simd128_vector_add(ca, cb)
    return NDArray(res_c)


def sub(a: Union[NDArray, object], b: Union[NDArray, object]) -> NDArray:
    """Vectorized SIMD128 subtraction: out = a - b."""
    ca = _ensure_ndarray(a)
    cb = _ensure_ndarray(b)
    res_c = _C.simd128_vector_sub(ca, cb)
    return NDArray(res_c)


def mul(a: Union[NDArray, object], b: Union[NDArray, object]) -> NDArray:
    """Vectorized SIMD128 multiplication: out = a * b."""
    ca = _ensure_ndarray(a)
    cb = _ensure_ndarray(b)
    res_c = _C.simd128_vector_mul(ca, cb)
    return NDArray(res_c)


def div(a: Union[NDArray, object], b: Union[NDArray, object]) -> NDArray:
    """Vectorized SIMD128 division: out = a / b."""
    ca = _ensure_ndarray(a)
    cb = _ensure_ndarray(b)
    res_c = _C.simd128_vector_div(ca, cb)
    return NDArray(res_c)


def fma(a: Union[NDArray, object], b: Union[NDArray, object], c: Union[NDArray, object]) -> NDArray:
    """Vectorized SIMD128 fused multiply-add: out = a * b + c."""
    ca = _ensure_ndarray(a)
    cb = _ensure_ndarray(b)
    cc = _ensure_ndarray(c)
    res_c = _C.simd128_vector_fma(ca, cb, cc)
    return NDArray(res_c)


def sum(a: Union[NDArray, object]) -> float:
    """Horizontal tree reduction sum using 128-bit SIMD registers."""
    ca = _ensure_ndarray(a)
    return _C.simd128_reduce_sum(ca)


def dot(a: Union[NDArray, object], b: Union[NDArray, object]) -> float:
    """Vector dot product using SIMD128 fused multiply-accumulate."""
    ca = _ensure_ndarray(a)
    cb = _ensure_ndarray(b)
    return _C.simd128_reduce_dot(ca, cb)


def min(a: Union[NDArray, object]) -> float:
    """Horizontal minimum reduction using SIMD128 registers."""
    ca = _ensure_ndarray(a)
    return _C.simd128_reduce_min(ca)


def max(a: Union[NDArray, object]) -> float:
    """Horizontal maximum reduction using SIMD128 registers."""
    ca = _ensure_ndarray(a)
    return _C.simd128_reduce_max(ca)


def gemm(A: Union[NDArray, object], B: Union[NDArray, object], alpha: float = 1.0, beta: float = 0.0) -> NDArray:
    """Micro-kernel tiled GEMM using 128-bit vector blocking: C = alpha * (A @ B) + beta * C."""
    ca = _ensure_ndarray(A)
    cb = _ensure_ndarray(B)
    res_c = _C.simd128_gemm(ca, cb, alpha, beta)
    return NDArray(res_c)
