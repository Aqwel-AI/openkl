"""
OpenKL RLHF Pipeline Coordinator & Trainer Engine (Track O, Phase 280).

Provides high-level coordination holding active policy, reference policy,
value critic, and reward model with DPO and PPO training pipelines.
"""

from typing import Optional, Any, Union
from ..ndarray import NDArray
from .dpo import DPOResult, _parse_dpo_loss_type, DPOLossType
from .gae import GAEResult
from .ppo import PPOResult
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


class RLHFConfig:
    """Hyperparameters for RLHF / DPO / PPO training runs."""
    def __init__(
        self,
        beta: float = 0.1,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        vf_clip_range: float = 0.2,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        learning_rate: float = 1e-5,
        ppo_epochs: int = 4,
        batch_size: int = 32,
        mini_batch_size: int = 8,
        normalize_advantages: bool = True
    ):
        self._handle = _openkl.RLHFConfig()
        self._handle.beta = float(beta)
        self._handle.gamma = float(gamma)
        self._handle.gae_lambda = float(gae_lambda)
        self._handle.clip_range = float(clip_range)
        self._handle.vf_clip_range = float(vf_clip_range)
        self._handle.vf_coef = float(vf_coef)
        self._handle.ent_coef = float(ent_coef)
        self._handle.learning_rate = float(learning_rate)
        self._handle.ppo_epochs = int(ppo_epochs)
        self._handle.batch_size = int(batch_size)
        self._handle.mini_batch_size = int(mini_batch_size)
        self._handle.normalize_advantages = bool(normalize_advantages)

    @property
    def beta(self) -> float:
        return self._handle.beta

    @beta.setter
    def beta(self, val: float):
        self._handle.beta = float(val)

    @property
    def gamma(self) -> float:
        return self._handle.gamma

    @gamma.setter
    def gamma(self, val: float):
        self._handle.gamma = float(val)

    @property
    def gae_lambda(self) -> float:
        return self._handle.gae_lambda

    @gae_lambda.setter
    def gae_lambda(self, val: float):
        self._handle.gae_lambda = float(val)

    @property
    def clip_range(self) -> float:
        return self._handle.clip_range

    @clip_range.setter
    def clip_range(self, val: float):
        self._handle.clip_range = float(val)

    @property
    def vf_coef(self) -> float:
        return self._handle.vf_coef

    @vf_coef.setter
    def vf_coef(self, val: float):
        self._handle.vf_coef = float(val)

    @property
    def ent_coef(self) -> float:
        return self._handle.ent_coef

    @ent_coef.setter
    def ent_coef(self, val: float):
        self._handle.ent_coef = float(val)


class PPORolloutResult:
    """Combined output containing GAE advantages and PPO objective metrics."""
    def __init__(self, handle):
        self.gae = GAEResult(handle.gae)
        self.ppo = PPOResult(handle.ppo)

    def __repr__(self) -> str:
        return f"PPORolloutResult(advantages={self.gae.advantages.shape}, policy_loss={self.ppo.mean_policy_loss:.4f})"


class RLHFCoordinator:
    """
    Coordinates DPO and PPO training pipelines across policy, reference,
    and value networks.
    """
    def __init__(self, config: Optional[RLHFConfig] = None):
        if config is None:
            config = RLHFConfig()
        self.config = config
        self._handle = _openkl.RLHFCoordinator(config._handle)

    def dpo_step(
        self,
        pi_chosen_logps: Any,
        pi_rejected_logps: Any,
        ref_chosen_logps: Any,
        ref_rejected_logps: Any,
        loss_type: Union[str, DPOLossType] = "sigmoid"
    ) -> DPOResult:
        """
        Execute single DPO alignment step evaluating loss, rewards, and accuracy.
        """
        h_pi_w = _to_handle(pi_chosen_logps, "float32")
        h_pi_l = _to_handle(pi_rejected_logps, "float32")
        h_ref_w = _to_handle(ref_chosen_logps, "float32")
        h_ref_l = _to_handle(ref_rejected_logps, "float32")
        lt = _parse_dpo_loss_type(loss_type)

        res = self._handle.dpo_step(h_pi_w, h_pi_l, h_ref_w, h_ref_l, lt)
        return DPOResult(res)

    def process_ppo_rollout(
        self,
        log_probs: Any,
        old_log_probs: Any,
        rewards: Any,
        values: Any,
        next_values: Optional[Any] = None,
        dones: Optional[Any] = None,
        mask: Optional[Any] = None
    ) -> PPORolloutResult:
        """
        Process PPO rollouts: computes GAE advantages, returns, and evaluates PPO loss.
        """
        h_lp = _to_handle(log_probs, "float32")
        h_olp = _to_handle(old_log_probs, "float32")
        h_r = _to_handle(rewards, "float32")
        h_v = _to_handle(values, "float32")
        h_nv = _to_handle(next_values, "float32") if next_values is not None else None
        h_d = _to_handle(dones, "float32") if dones is not None else None
        h_m = _to_handle(mask, "float32") if mask is not None else None

        res = self._handle.process_ppo_rollout(h_lp, h_olp, h_r, h_v, h_nv, h_d, h_m)
        return PPORolloutResult(res)
