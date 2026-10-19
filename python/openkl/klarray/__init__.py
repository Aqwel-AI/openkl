"""
OpenKL Array Engine (openkl.klarray).

High-performance, hardware-accelerated multidimensional tensor and array computing.
Provides SIMD CPU vectorization, Apple Silicon Metal acceleration, NVIDIA CUDA UVA,
and automatic mixed precision (BF16, FP8, INT4).
"""

from typing import Any, Tuple, Optional, Union, List

# Core NDArray class
from ..ndarray import NDArray

# Device Management
from ..numpy import (
    set_device,
    get_device,
    device,
    set_global_default_device,
    get_global_default_device,
    get_device_thresholds,
    set_device_thresholds,
    reset_device_thresholds,
    profile,
    autotune,
    Stream,
    Event,
    stream,
)

# Array Creation Routines
from ..numpy import (
    array,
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
)

# Data Types
from ..numpy import (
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
)

# Element-wise Math & Trigonometry
from ..numpy import (
    sin, cos, tan, arcsin, arccos, arctan,
    exp, log, log2, log10, sqrt,
    sinh, cosh, tanh,
    floor, ceil, trunc, round_, around, clip, copysign,
    negative, absolute,
)

# Arithmetic & Linear Algebra Operations
from ..numpy import (
    add, subtract, multiply, divide, true_divide, floor_divide,
    remainder, mod, power,
    matmul, dot, vdot, inner, outer, tensordot, einsum, trace,
)

# Bitwise & Logical Operations
from ..numpy import (
    equal, not_equal, less, less_equal, greater, greater_equal,
    maximum, minimum,
    bitwise_and, bitwise_or, bitwise_xor, bitwise_not, invert,
    left_shift, right_shift,
    where, nonzero,
)

# Reductions & Statistics
from ..numpy import (
    sum, prod, amin, amax, mean, var, std,
    argmin, argmax, nanmin, nanmax, nanargmin, nanargmax,
    cumsum, cumprod, cummin, cummax,
    quantile, percentile, median,
)

# Shape Manipulation & Array Joining/Splitting
from ..numpy import (
    reshape, transpose, swapaxes, ravel, squeeze, expand_dims,
    broadcast_to, broadcast_arrays,
    concatenate, stack, vstack, hstack, dstack,
    split, array_split,
)

# Sorting, Searching & Set Operations
from ..numpy import (
    sort, argsort,
    unique, intersect1d, isin, setdiff1d, union1d,
)

# Signal, Numerical Differentiation & Polynomials
from ..numpy import (
    convolve, correlate, polyval, polyfit, roots,
    diff, ediff1d, gradient, interp,
)

# Memory & I/O
from ..numpy import (
    shares_memory, may_share_memory,
    save, load,
)

# Quantization & Compression
from ..numpy import (
    quantize_int8, dequantize_int8,
    quantize_int4, dequantize_int4,
    quantize_fp8, dequantize_fp8,
    matmul_quantized,
)

# Submodules
from ..numpy import random
from ..numpy import linalg
from ..numpy import fft

def __getattr__(name: str) -> Any:
    """Forward any specialized or extended attributes to the underlying numpy module."""
    from .. import numpy as _np
    return getattr(_np, name)

__all__ = [
    # Core & Device
    "NDArray",
    "set_device",
    "get_device",
    "device",
    "get_device_thresholds",
    "set_device_thresholds",
    "reset_device_thresholds",
    # Creation
    "array",
    "zeros",
    "ones",
    "empty",
    "full",
    "full_like",
    "arange",
    "linspace",
    "asarray",
    "ascontiguousarray",
    "asfortranarray",
    "from_dlpack",
    "from_torch",
    "from_jax",
    # Types
    "float64",
    "float32",
    "float16",
    "bfloat16",
    "bf16",
    "fp8_e4m3",
    "fp8_e5m2",
    "int4",
    "int64",
    "int32",
    "int16",
    "int8",
    "uint64",
    "uint32",
    "uint16",
    "uint8",
    "bool_",
    "promote_types",
    "can_cast",
    # Math & Trig
    "sin", "cos", "tan", "arcsin", "arccos", "arctan",
    "exp", "log", "log2", "log10", "sqrt",
    "sinh", "cosh", "tanh",
    "floor", "ceil", "trunc", "round_", "around", "clip", "copysign",
    "negative", "absolute",
    # Arithmetic & LinAlg
    "add", "subtract", "multiply", "divide", "true_divide", "floor_divide",
    "remainder", "mod", "power",
    "matmul", "dot", "vdot", "inner", "outer", "tensordot", "einsum", "trace",
    # Logic & Bitwise
    "equal", "not_equal", "less", "less_equal", "greater", "greater_equal",
    "maximum", "minimum",
    "bitwise_and", "bitwise_or", "bitwise_xor", "bitwise_not", "invert",
    "left_shift", "right_shift",
    "where", "nonzero",
    # Reductions
    "sum", "prod", "amin", "amax", "mean", "var", "std",
    "argmin", "argmax", "nanmin", "nanmax", "nanargmin", "nanargmax",
    "cumsum", "cumprod", "cummin", "cummax",
    "quantile", "percentile", "median",
    # Shapes
    "reshape", "transpose", "swapaxes", "ravel", "squeeze", "expand_dims",
    "broadcast_to", "broadcast_arrays",
    "concatenate", "stack", "vstack", "hstack", "dstack",
    "split", "array_split",
    # Sorting & Sets
    "sort", "argsort",
    "unique", "intersect1d", "isin", "setdiff1d", "union1d",
    # Signal
    "convolve", "correlate", "polyval", "polyfit", "roots",
    "diff", "ediff1d", "gradient", "interp",
    # Memory & IO
    "shares_memory", "may_share_memory",
    "save", "load",
    # Quantization
    "quantize_int8", "dequantize_int8",
    "quantize_int4", "dequantize_int4",
    "quantize_fp8", "dequantize_fp8",
    "matmul_quantized",
    # Submodules
    "random",
    "linalg",
    "fft",
]
