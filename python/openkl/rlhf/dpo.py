"""
OpenKL Direct Preference Optimization (DPO) (Track O, Phase 277).

Implements the DPO objective:
    L_DPO = - E_{(x, y_w, y_l)} [ log sigma( beta * log(pi(y_w)/ref(y_w)) - beta * log(pi(y_l)/ref(y_l)) ) ]
"""

from typing import Optional, Tuple, Any, Union
from ..ndarray import NDArray
try:
    from .. import _openkl
except ImportError:
    import _openkl

DPOLossType = _openkl.DPOLossType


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


def _parse_dpo_loss_type(loss_type: Union[str, DPOLossType]) -> DPOLossType:
    if isinstance(loss_type, DPOLossType):
        return loss_type
    lt = str(loss_type).lower()
    if lt in ("sigmoid", "standard"):
        return DPOLossType.Sigmoid
    elif lt == "hinge":
        return DPOLossType.Hinge
    elif lt == "ipo":
        return DPOLossType.IPO
    elif lt == "kto":
        return DPOLossType.KTO
    raise ValueError(f"Unknown DPO loss type: {loss_type} (expected 'sigmoid', 'hinge', 'ipo', or 'kto')")


class DPOResult:
    """Result of DPO loss evaluation containing rewards, margins, and accuracy."""
    def __init__(self, handle):
        self._handle = handle

    @property
    def loss(self) -> NDArray:
        return NDArray(self._handle.loss)

    @property
    def chosen_rewards(self) -> NDArray:
        return NDArray(self._handle.chosen_rewards)

    @property
    def rejected_rewards(self) -> NDArray:
        return NDArray(self._handle.rejected_rewards)

    @property
    def reward_margin(self) -> NDArray:
        return NDArray(self._handle.reward_margin)

    @property
    def accuracy(self) -> NDArray:
        return NDArray(self._handle.accuracy)

    @property
    def mean_loss(self) -> float:
        return self._handle.mean_loss

    @property
    def mean_accuracy(self) -> float:
        return self._handle.mean_accuracy

    @property
    def mean_reward_margin(self) -> float:
        return self._handle.mean_reward_margin

    def __repr__(self) -> str:
        return (f"DPOResult(mean_loss={self.mean_loss:.4f}, "
                f"mean_accuracy={self.mean_accuracy:.2%}, "
                f"mean_reward_margin={self.mean_reward_margin:.4f})")


def compute_dpo_loss(
    pi_chosen_logps: Any,
    pi_rejected_logps: Any,
    ref_chosen_logps: Any,
    ref_rejected_logps: Any,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    loss_type: Union[str, DPOLossType] = "sigmoid"
) -> DPOResult:
    """
    Compute DPO loss and implicit reward metrics.
    
    Args:
        pi_chosen_logps: Log probabilities of chosen sequence under policy [B]
        pi_rejected_logps: Log probabilities of rejected sequence under policy [B]
        ref_chosen_logps: Log probabilities of chosen sequence under reference [B]
        ref_rejected_logps: Log probabilities of rejected sequence under reference [B]
        beta: KL temperature coefficient (default: 0.1)
        label_smoothing: Optional label smoothing (default: 0.0)
        loss_type: Loss formulation ('sigmoid', 'hinge', 'ipo', 'kto')
        
    Returns:
        DPOResult
    """
    h_pi_w = _to_handle(pi_chosen_logps, "float32")
    h_pi_l = _to_handle(pi_rejected_logps, "float32")
    h_ref_w = _to_handle(ref_chosen_logps, "float32")
    h_ref_l = _to_handle(ref_rejected_logps, "float32")
    lt = _parse_dpo_loss_type(loss_type)

    res = _openkl.compute_dpo_loss(h_pi_w, h_pi_l, h_ref_w, h_ref_l, float(beta), float(label_smoothing), lt)
    return DPOResult(res)


def dpo_loss_backward(
    pi_chosen_logps: Any,
    pi_rejected_logps: Any,
    ref_chosen_logps: Any,
    ref_rejected_logps: Any,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    loss_type: Union[str, DPOLossType] = "sigmoid"
) -> Tuple[NDArray, NDArray]:
    """
    Compute analytical gradient of DPO loss with respect to chosen and rejected log probabilities.
    
    Returns:
        Tuple of (grad_pi_chosen [B], grad_pi_rejected [B])
    """
    h_pi_w = _to_handle(pi_chosen_logps, "float32")
    h_pi_l = _to_handle(pi_rejected_logps, "float32")
    h_ref_w = _to_handle(ref_chosen_logps, "float32")
    h_ref_l = _to_handle(ref_rejected_logps, "float32")
    lt = _parse_dpo_loss_type(loss_type)

    res = _openkl.dpo_loss_backward(h_pi_w, h_pi_l, h_ref_w, h_ref_l, float(beta), float(label_smoothing), lt)
    return (NDArray(res[0]), NDArray(res[1]))
