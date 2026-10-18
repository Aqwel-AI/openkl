"""
OpenKL Parallel Prefix Scan & Causal Convolutions (Phases 261 & 264).
Provides Work-Efficient Blelloch Associative Scans, First-Order Recurrences,
and 1D Causal Convolutions with ring-buffer state retention.
"""

from typing import Optional, Union, Any
from ..ndarray import NDArray
try:
    from .. import _openkl
except ImportError:
    import _openkl

ScanOp = _openkl.ScanOp


def _to_handle(x: Any, dtype: Optional[str] = "float32"):
    if x is None:
        return None
    from ..numpy import asarray
    if isinstance(x, NDArray):
        arr = x
        if dtype and arr.dtype != dtype:
            arr = arr.astype(dtype)
    else:
        arr = asarray(x, dtype=dtype)
    return arr._handle


def _parse_scan_op(op: Union[str, _openkl.ScanOp]) -> _openkl.ScanOp:
    if isinstance(op, _openkl.ScanOp):
        return op
    s = str(op).lower()
    if s in ("sum", "add"):
        return _openkl.ScanOp.Sum
    elif s in ("prod", "mul", "product"):
        return _openkl.ScanOp.Prod
    elif s in ("min", "minimum"):
        return _openkl.ScanOp.Min
    elif s in ("max", "maximum"):
        return _openkl.ScanOp.Max
    return _openkl.ScanOp.Sum


# =========================================================================
# Phase 261: Work-Efficient Parallel Prefix Scan
# =========================================================================

def parallel_prefix_scan(
    input: Any,
    axis: int = -1,
    op: Union[str, _openkl.ScanOp] = "sum",
    exclusive: bool = False
) -> NDArray:
    """
    Work-efficient parallel prefix scan (Blelloch tree scan).
    Computes cumulative associative reduction along specified axis in O(N) work and O(log N) depth.
    """
    h_in = _to_handle(input, "float32")
    scan_op = _parse_scan_op(op)
    return NDArray(_openkl.parallel_prefix_scan(h_in, int(axis), scan_op, bool(exclusive)))


def parallel_associative_recurrence(
    a: Any,
    b: Any,
    axis: int = -1
) -> NDArray:
    """
    Solve first-order linear recurrence h_t = a_t * h_{t-1} + b_t via parallel associative scan.
    """
    h_a = _to_handle(a, "float32")
    h_b = _to_handle(b, "float32")
    return NDArray(_openkl.parallel_associative_recurrence(h_a, h_b, int(axis)))


# =========================================================================
# Phase 264: Causal 1D Depthwise Convolutions
# =========================================================================

def causal_conv1d(
    input: Any,
    weight: Any,
    bias: Optional[Any] = None,
    activation: str = "silu"
) -> NDArray:
    """
    1D Causal Depthwise Convolution over sequence tensor [B, D, L] with filter [D, 1, K].
    Applies strict left-padding of (K - 1) tokens.
    """
    h_in = _to_handle(input, "float32")
    h_w = _to_handle(weight, "float32")
    h_b = _to_handle(bias, "float32") if bias is not None else None
    return NDArray(_openkl.causal_conv1d(h_in, h_w, h_b, str(activation)))


def causal_conv1d_update(
    x_t: Any,
    conv_state: NDArray,
    weight: Any,
    bias: Optional[Any] = None,
    activation: str = "silu"
) -> NDArray:
    """
    Single-token autoregressive update with ring-buffer state retention in O(1) time.
    x_t: [B, D]
    conv_state: [B, D, K - 1] (updated in-place)
    weight: [D, 1, K] or [D, K]
    Returns: [B, D]
    """
    h_x = _to_handle(x_t, "float32")
    h_w = _to_handle(weight, "float32")
    h_b = _to_handle(bias, "float32") if bias is not None else None
    return NDArray(_openkl.causal_conv1d_update(h_x, conv_state._handle, h_w, h_b, str(activation)))
