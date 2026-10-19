"""
OpenKL SmoothQuant W8A8 Quantization (Track N, Phase 273).

SmoothQuant mitigates activation outlier difficulty by migrating scale from
activations to weights via mathematically equivalent transformation:
    Y = (X * diag(s)^-1) * (diag(s) * W)
enabling uniform INT8 quantization across both activations and weights.
"""

from typing import Optional, Tuple, Any
from ..ndarray import NDArray
try:
    from .. import _openkl
except ImportError:
    import _openkl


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


class SmoothQuantResult:
    """Result of SmoothQuant transformation containing transformed W and INT8 parameters."""
    def __init__(self, handle):
        self._handle = handle

    @property
    def smoothed_W(self) -> NDArray:
        return NDArray(self._handle.smoothed_W)

    @property
    def smoothing_scales(self) -> NDArray:
        return NDArray(self._handle.smoothing_scales)

    @property
    def W_int8(self) -> NDArray:
        return NDArray(self._handle.W_int8)

    @property
    def W_scales(self) -> NDArray:
        return NDArray(self._handle.W_scales)

    def __repr__(self) -> str:
        return f"SmoothQuantResult(W_int8={self.W_int8.shape})"


def smoothquant_compute_scales(act_max: Any, weight_max: Any, alpha: float = 0.5) -> NDArray:
    """
    Compute per-channel migration scales: s = act_max^alpha / weight_max^(1 - alpha).
    
    Args:
        act_max: Maximum absolute activation per channel [K]
        weight_max: Maximum absolute weight per channel [K]
        alpha: Migration factor (0.5 balances activation & weight difficulty)
        
    Returns:
        Scaling vector s [K]
    """
    h_am = _to_handle(act_max, "float32")
    h_wm = _to_handle(weight_max, "float32")
    res = _openkl.smoothquant_compute_scales(h_am, h_wm, float(alpha))
    return NDArray(res)


def smoothquant_transform(X: Any, W: Any, scales: Any) -> Tuple[NDArray, NDArray]:
    """
    Apply SmoothQuant transformation: X_smooth = X / s, W_smooth = W * s.
    
    Args:
        X: Activations [B, K]
        W: Weights [M, K]
        scales: Channel migration scales [K]
        
    Returns:
        Tuple of (X_smooth, W_smooth)
    """
    h_x = _to_handle(X, "float32")
    h_w = _to_handle(W, "float32")
    h_s = _to_handle(scales, "float32")
    res = _openkl.smoothquant_transform(h_x, h_w, h_s)
    return (NDArray(res[0]), NDArray(res[1]))


def quantize_int8_per_tensor(X: Any) -> Tuple[NDArray, float]:
    """
    Quantize tensor X to symmetric INT8 with per-tensor scalar scale.
    
    Args:
        X: Tensor to quantize
        
    Returns:
        Tuple of (X_int8 [int8], scale [float])
    """
    h_x = _to_handle(X, "float32")
    res = _openkl.quantize_int8_per_tensor(h_x)
    return (NDArray(res[0]), float(res[1]))


def quantize_int8_per_channel(W: Any) -> Tuple[NDArray, NDArray]:
    """
    Quantize 2D weight matrix W [M, K] to symmetric INT8 with per-channel (row) scale.
    
    Args:
        W: Weight matrix [M, K]
        
    Returns:
        Tuple of (W_int8 [int8], scales [float32] of length M)
    """
    h_w = _to_handle(W, "float32")
    res = _openkl.quantize_int8_per_channel(h_w)
    return (NDArray(res[0]), NDArray(res[1]))


def w8a8_gemm(X_int8: Any, W_int8: Any, x_scale: float, w_scales: Any, bias: Optional[Any] = None) -> NDArray:
    """
    Fused INT8 x INT8 -> FP32 General Matrix Multiplication with per-channel scaling.
    
    Args:
        X_int8: Quantized activations [B, K]
        W_int8: Quantized weights [M, K]
        x_scale: Scalar scale for X
        w_scales: Per-row scales for W [M]
        bias: Optional bias vector [M]
        
    Returns:
        FP32 result [B, M]
    """
    h_x = _to_handle(X_int8, "int8")
    h_w = _to_handle(W_int8, "int8")
    h_ws = _to_handle(w_scales, "float32")
    h_b = _to_handle(bias, "float32") if bias is not None else None
    res = _openkl.w8a8_gemm(h_x, h_w, float(x_scale), h_ws, h_b)
    return NDArray(res)
