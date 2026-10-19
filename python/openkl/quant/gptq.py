"""
OpenKL Generalized Post-Training Quantization (GPTQ) (Track N, Phase 272).

GPTQ performs second-order Optimal Brain Surgeon (OBS) weight updates using
the empirical activation Hessian matrix to compensate for quantization error.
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


class GPTQQuantResult:
    """Result of GPTQ quantization containing packed weights, scales, and zeros."""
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
        return (f"GPTQQuantResult(in_features={self.in_features}, "
                f"out_features={self.out_features}, bits={self.bits}, "
                f"group_size={self.group_size})")


def gptq_compute_hessian(X: Any) -> NDArray:
    """
    Compute empirical activation Hessian: H = 2 * (X^T * X) / B.
    
    Args:
        X: Calibration activations [B, K]
        
    Returns:
        Hessian matrix [K, K]
    """
    h_x = _to_handle(X, "float32")
    res = _openkl.gptq_compute_hessian(h_x)
    return NDArray(res)


def gptq_invert_hessian(H: Any, damping: float = 0.01) -> NDArray:
    """
    Compute damped inverse Hessian H_inv using Cholesky decomposition.
    
    Args:
        H: Hessian matrix [K, K]
        damping: Diagonal damping factor ratio (default: 0.01)
        
    Returns:
        Inverse Hessian [K, K]
    """
    h_h = _to_handle(H, "float32")
    res = _openkl.gptq_invert_hessian(h_h, float(damping))
    return NDArray(res)


def gptq_quantize(W: Any, H: Any, bits: int = 4, group_size: int = 128, damping: float = 0.01) -> GPTQQuantResult:
    """
    Run GPTQ row-by-row / column-by-column quantization with OBS error compensation.
    
    Args:
        W: Weight matrix [M, K]
        H: Hessian matrix [K, K]
        bits: Bit width (4, 3, or 2)
        group_size: Quantization group size (default: 128)
        damping: Diagonal damping ratio (default: 0.01)
        
    Returns:
        GPTQQuantResult
    """
    h_w = _to_handle(W, "float32")
    h_h = _to_handle(H, "float32")
    res = _openkl.gptq_quantize(h_w, h_h, int(bits), int(group_size), float(damping))
    return GPTQQuantResult(res)


def gptq_quantize_layer(W: Any, X_calib: Any, bits: int = 4, group_size: int = 128, damping: float = 0.01) -> GPTQQuantResult:
    """
    End-to-end GPTQ quantization pipeline for a single linear layer.
    
    Args:
        W: Weight matrix [M, K]
        X_calib: Calibration input activations [B, K]
        bits: Bit width (4, 3, or 2)
        group_size: Group size (default: 128)
        damping: Damping factor (default: 0.01)
        
    Returns:
        GPTQQuantResult ready for inference execution
    """
    h_w = _to_handle(W, "float32")
    h_xc = _to_handle(X_calib, "float32")
    res = _openkl.gptq_quantize_layer(h_w, h_xc, int(bits), int(group_size), float(damping))
    return GPTQQuantResult(res)
