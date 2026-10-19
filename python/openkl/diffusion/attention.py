"""
OpenKL Spatial Cross-Attention & adaLN-Zero Modulation (Track M, Phase 268).

Provides modulated LayerNorm (adaLN-Zero) with scale/shift parameters,
gated residual connections, and multi-head spatial cross/self-attention.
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


def adaln_modulate(
    x: Any,
    gamma: Any,
    beta: Any,
    eps: float = 1e-5
) -> NDArray:
    """
    Adaptive LayerNorm (adaLN) modulation:
    1. hat{x} = LayerNorm(x, eps)
    2. out = hat{x} * (1 + gamma) + beta
    """
    hx = _to_handle(x, "float32")
    hg = _to_handle(gamma, "float32")
    hb = _to_handle(beta, "float32")
    return NDArray(_openkl.adaln_modulate(hx, hg, hb, float(eps)))


def adaln_scale_shift(
    norm_x: Any,
    gamma: Any,
    beta: Any
) -> NDArray:
    """
    Affine modulation for pre-normalized inputs:
    out = norm_x * (1 + gamma) + beta
    """
    hn = _to_handle(norm_x, "float32")
    hg = _to_handle(gamma, "float32")
    hb = _to_handle(beta, "float32")
    return NDArray(_openkl.adaln_scale_shift(hn, hg, hb))


def gated_residual(
    x: Any,
    branch_output: Any,
    alpha: Any
) -> NDArray:
    """
    Gated residual connection with scale alpha:
    out = x + alpha * branch_output
    """
    hx = _to_handle(x, "float32")
    hb = _to_handle(branch_output, "float32")
    ha = _to_handle(alpha, "float32")
    return NDArray(_openkl.gated_residual(hx, hb, ha))


def spatial_cross_attention(
    Q: Any,
    K: Any,
    V: Any,
    num_heads: int,
    scale: float = -1.0,
    mask: Optional[Any] = None
) -> NDArray:
    """
    Multi-Head Spatial Cross-Attention:
    Projects spatial query tokens against context key/value tokens (e.g. text embeddings).
    - Q: [B, L_q, D]
    - K: [B, L_k, D]
    - V: [B, L_k, D]
    - num_heads: number of attention heads (D % num_heads == 0)
    """
    hq = _to_handle(Q, "float32")
    hk = _to_handle(K, "float32")
    hv = _to_handle(V, "float32")
    hm = _to_handle(mask, "float32") if mask is not None else None
    return NDArray(_openkl.spatial_cross_attention(hq, hk, hv, int(num_heads), float(scale), hm))


def spatial_self_attention(
    x: Any,
    num_heads: int,
    scale: float = -1.0,
    mask: Optional[Any] = None
) -> NDArray:
    """
    Multi-Head Spatial Self-Attention:
    Convenience wrapper where Q = K = V = x.
    - x: [B, L, D]
    """
    hx = _to_handle(x, "float32")
    hm = _to_handle(mask, "float32") if mask is not None else None
    return NDArray(_openkl.spatial_self_attention(hx, int(num_heads), float(scale), hm))
