"""
OpenKL Proximal Policy Optimization (PPO) Clipped Surrogate Loss (Track O, Phase 279).

Implements the PPO clipped surrogate objective with value function clipping,
policy entropy regularization, and KL divergence tracking.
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


class PPOResult:
    """Result of PPO loss computation."""
    def __init__(self, handle):
        self._handle = handle

    @property
    def total_loss(self) -> NDArray:
        return NDArray(self._handle.total_loss)

    @property
    def policy_loss(self) -> NDArray:
        return NDArray(self._handle.policy_loss)

    @property
    def value_loss(self) -> NDArray:
        return NDArray(self._handle.value_loss)

    @property
    def entropy(self) -> NDArray:
        return NDArray(self._handle.entropy)

    @property
    def approx_kl(self) -> NDArray:
        return NDArray(self._handle.approx_kl)

    @property
    def clip_fraction(self) -> NDArray:
        return NDArray(self._handle.clip_fraction)

    @property
    def mean_policy_loss(self) -> float:
        return self._handle.mean_policy_loss

    @property
    def mean_value_loss(self) -> float:
        return self._handle.mean_value_loss

    @property
    def mean_entropy(self) -> float:
        return self._handle.mean_entropy

    @property
    def mean_approx_kl(self) -> float:
        return self._handle.mean_approx_kl

    @property
    def mean_clip_frac(self) -> float:
        return self._handle.mean_clip_frac

    def __repr__(self) -> str:
        return (f"PPOResult(policy_loss={self.mean_policy_loss:.4f}, "
                f"value_loss={self.mean_value_loss:.4f}, "
                f"approx_kl={self.mean_approx_kl:.4f}, "
                f"clip_fraction={self.mean_clip_frac:.2%})")


def compute_ppo_loss(
    log_probs: Any,
    old_log_probs: Any,
    advantages: Any,
    values: Any,
    returns: Any,
    old_values: Optional[Any] = None,
    mask: Optional[Any] = None,
    clip_range: float = 0.2,
    vf_clip_range: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.01
) -> PPOResult:
    """
    Compute PPO clipped surrogate objective with value function loss and entropy regularization.
    
    Args:
        log_probs: Current policy log-probabilities [B, T]
        old_log_probs: Rollout policy log-probabilities [B, T]
        advantages: GAE advantage estimates [B, T]
        values: Current value predictions [B, T]
        returns: Empirical return targets [B, T]
        old_values: Optional rollout value predictions for value clipping [B, T]
        mask: Optional valid token/step mask [B, T]
        clip_range: PPO clipping epsilon (default: 0.2)
        vf_clip_range: Value clipping parameter (default: 0.2)
        vf_coef: Value loss coefficient (default: 0.5)
        ent_coef: Entropy bonus coefficient (default: 0.01)
        
    Returns:
        PPOResult
    """
    h_lp = _to_handle(log_probs, "float32")
    h_olp = _to_handle(old_log_probs, "float32")
    h_adv = _to_handle(advantages, "float32")
    h_v = _to_handle(values, "float32")
    h_ret = _to_handle(returns, "float32")
    h_ov = _to_handle(old_values, "float32") if old_values is not None else None
    h_m = _to_handle(mask, "float32") if mask is not None else None

    res = _openkl.compute_ppo_loss(
        h_lp, h_olp, h_adv, h_v, h_ret, h_ov, h_m,
        float(clip_range), float(vf_clip_range), float(vf_coef), float(ent_coef)
    )
    return PPOResult(res)


def compute_kl_divergence(
    log_probs: Any,
    ref_log_probs: Any,
    mask: Optional[Any] = None,
    use_k3_estimator: bool = False
) -> NDArray:
    """
    Compute point-wise KL divergence between current policy and reference model.
    """
    h_lp = _to_handle(log_probs, "float32")
    h_rlp = _to_handle(ref_log_probs, "float32")
    h_m = _to_handle(mask, "float32") if mask is not None else None
    res = _openkl.compute_kl_divergence(h_lp, h_rlp, h_m, bool(use_k3_estimator))
    return NDArray(res)
