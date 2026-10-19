"""
OpenKL Activation-Aware Weight Quantization (AWQ) (Track N, Phase 271).

AWQ protects the salient 1% of weight channels identified by activation magnitude,
enabling low-bit quantization (INT4/INT3/INT2) with minimal perplexity degradation.
"""

from typing import Optional, Any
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


class AWQQuantResult:
    """Result of AWQ quantization containing packed weights, scales, and zeros."""
    def __init__(self, handle):
        self._handle = handle

    @property
    def qweight(self) -> NDArray:
        return NDArray(self._handle.qweight)

    @property
    def scales(self) -> NDArray:
        return NDArray(self._handle.scales)

    @property
    def zeros(self) -> Optional[NDArray]:
        z = self._handle.zeros
        return NDArray(z) if z is not None else None

    @property
    def bits(self) -> int:
        return self._handle.bits

    @property
    def group_size(self) -> int:
        return self._handle.group_size

    @property
    def in_features(self) -> int:
        return self._handle.in_features

    @property
    def out_features(self) -> int:
        return self._handle.out_features

    def __repr__(self) -> str:
        return (f"AWQQuantResult(in_features={self.in_features}, "
                f"out_features={self.out_features}, bits={self.bits}, "
                f"group_size={self.group_size})")


def awq_profile_activations(X: Any, top_k_ratio: float = 0.01) -> NDArray:
    """
    Profile activation magnitudes to determine channel saliency.
    
    Args:
        X: Calibration activations [B, K]
        top_k_ratio: Fraction of top channels to identify (default: 0.01)
        
    Returns:
        Per-channel activation scales s_X [K]
    """
    h_x = _to_handle(X, "float32")
    res = _openkl.awq_profile_activations(h_x, float(top_k_ratio))
    return NDArray(res)


def awq_compute_scale_factors(W: Any, s_X: Any, alpha: float = 0.5, group_size: int = 128) -> NDArray:
    """
    Compute per-channel scale factors protecting salient weights.
    
    Args:
        W: Weight matrix [M, K]
        s_X: Activation saliency vector [K]
        alpha: Grid search protection hyperparameter (default: 0.5)
        group_size: Quantization group size (default: 128)
        
    Returns:
        Protection scales [K]
    """
    h_w = _to_handle(W, "float32")
    h_sx = _to_handle(s_X, "float32")
    res = _openkl.awq_compute_scale_factors(h_w, h_sx, float(alpha), int(group_size))
    return NDArray(res)


def awq_quantize(W: Any, channel_scales: Any, bits: int = 4, group_size: int = 128) -> AWQQuantResult:
    """
    Quantize weights using AWQ channel scaling and pack into low-bit representation.
    
    Args:
        W: Weight matrix [M, K]
        channel_scales: Protection scales [K]
        bits: Bit width (4, 3, or 2)
        group_size: Quantization group size (default: 128)
        
    Returns:
        AWQQuantResult containing packed weights, scales, and zeros
    """
    h_w = _to_handle(W, "float32")
    h_cs = _to_handle(channel_scales, "float32")
    res = _openkl.awq_quantize(h_w, h_cs, int(bits), int(group_size))
    return AWQQuantResult(res)


def awq_quantize_layer(W: Any, X_calib: Any, bits: int = 4, group_size: int = 128, alpha: float = 0.5) -> AWQQuantResult:
    """
    End-to-end AWQ quantization pipeline for a single linear layer.
    
    Args:
        W: Weight matrix [M, K]
        X_calib: Calibration input activations [B, K]
        bits: Bit width (4, 3, or 2)
        group_size: Group size (default: 128)
        alpha: AWQ alpha factor (default: 0.5)
        
    Returns:
        AWQQuantResult ready for inference execution
    """
    h_w = _to_handle(W, "float32")
    h_xc = _to_handle(X_calib, "float32")
    res = _openkl.awq_quantize_layer(h_w, h_xc, int(bits), int(group_size), float(alpha))
    return AWQQuantResult(res)
