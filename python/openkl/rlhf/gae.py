"""
OpenKL Generalized Advantage Estimation (GAE-lambda) (Track O, Phase 278).

Evaluates temporal difference residuals and discounted advantage estimates:
    A_t = delta_t + (gamma * lambda) * (1 - done_t) * A_{t+1}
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


class GAEResult:
    """Result of GAE computation containing advantages, returns, and TD errors."""
    def __init__(self, handle):
        self._handle = handle

    @property
    def advantages(self) -> NDArray:
        return NDArray(self._handle.advantages)

    @property
    def returns(self) -> NDArray:
        return NDArray(self._handle.returns)

    @property
    def td_errors(self) -> NDArray:
        return NDArray(self._handle.td_errors)

    def __repr__(self) -> str:
        return f"GAEResult(advantages={self.advantages.shape})"


def compute_gae(
    rewards: Any,
    values: Any,
    next_values: Optional[Any] = None,
    dones: Optional[Any] = None,
    mask: Optional[Any] = None,
    gamma: float = 0.99,
    lambda_: float = 0.95,
    normalize: bool = True
) -> GAEResult:
    """
    Compute Generalized Advantage Estimation across sequences.
    
    Args:
        rewards: Rewards tensor [B, T]
        values: Value predictions V(s_t) [B, T]
        next_values: Bootstrap value V(s_T) [B] (optional)
        dones: Terminal indicators [B, T] (optional)
        mask: Valid token/step mask [B, T] (optional)
        gamma: Discount factor (default: 0.99)
        lambda_: GAE trace parameter (default: 0.95)
        normalize: Standardize advantages across valid tokens (default: True)
        
    Returns:
        GAEResult with .advantages, .returns, .td_errors
    """
    h_r = _to_handle(rewards, "float32")
    h_v = _to_handle(values, "float32")
    h_nv = _to_handle(next_values, "float32") if next_values is not None else None
    h_d = _to_handle(dones, "float32") if dones is not None else None
    h_m = _to_handle(mask, "float32") if mask is not None else None

    res = _openkl.compute_gae(h_r, h_v, h_nv, h_d, h_m, float(gamma), float(lambda_), bool(normalize))
    return GAEResult(res)
