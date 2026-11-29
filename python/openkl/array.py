"""
OpenKL Array Module & Callable Constructor (openkl.array).

Supports both module-level and function-level ergonomics:

Module usage:
    >>> import openkl.array as ka
    >>> a = ka([1, 2, 3, 4])
    >>> z = ka.zeros((2, 2))
    >>> ka.set_device("gpu")

Direct alias import:
    >>> from openkl import array as ka
    >>> a = ka([1, 2, 3])
    >>> b = ka.ones((3, 3))
"""

import sys
from types import ModuleType
from typing import Any

from .klarray import (
    array as _array_fn,
    zeros,
    ones,
    empty,
    full,
    full_like,
    arange,
    linspace,
    asarray,
    ascontiguousarray,
    asfortranarray,
    from_dlpack,
    from_torch,
    from_jax,
    NDArray,
    set_device,
    get_device,
    device,
    float64,
    float32,
    float16,
    bfloat16,
    bf16,
    fp8_e4m3,
    fp8_e5m2,
    int4,
    int64,
    int32,
    int16,
    int8,
    uint64,
    uint32,
    uint16,
    uint8,
    bool_,
    promote_types,
    can_cast,
    sin, cos, tan, arcsin, arccos, arctan,
    exp, log, log2, log10, sqrt,
    sinh, cosh, tanh,
    floor, ceil, trunc, round_, around, clip, copysign,
    negative, absolute,
    add, subtract, multiply, divide, true_divide, floor_divide,
    remainder, mod, power,
    matmul, dot, vdot, inner, outer, tensordot, einsum, trace,
    equal, not_equal, less, less_equal, greater, greater_equal,
    maximum, minimum,
    bitwise_and, bitwise_or, bitwise_xor, bitwise_not, invert,
    left_shift, right_shift,
    where, nonzero,
    sum, prod, amin, amax, mean, var, std,
    argmin, argmax, nanmin, nanmax, nanargmin, nanargmax,
    cumsum, cumprod, cummin, cummax,
    quantile, percentile, median,
    reshape, transpose, swapaxes, ravel, squeeze, expand_dims,
    broadcast_to, broadcast_arrays,
    concatenate, stack, vstack, hstack, dstack,
    split, array_split,
    sort, argsort,
    unique, intersect1d, isin, setdiff1d, union1d,
    convolve, correlate, polyval, polyfit, roots,
    diff, ediff1d, gradient, interp,
    shares_memory, may_share_memory,
    save, load,
    quantize_int8, dequantize_int8,
    quantize_int4, dequantize_int4,
    quantize_fp8, dequantize_fp8,
    matmul_quantized,
    random,
    linalg,
    fft,
)

class _ArrayCallableModule(ModuleType):
    """Callable module allowing `ka([1, 2, 3])` as well as `ka.zeros(...)`."""
    def __call__(self, *args: Any, **kwargs: Any) -> NDArray:
        return _array_fn(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        from . import klarray
        return getattr(klarray, name)

# Transform the module into a callable module
sys.modules[__name__].__class__ = _ArrayCallableModule
