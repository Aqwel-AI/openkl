"""
OpenKL Reinforcement Learning from Human Feedback (RLHF), DPO & Alignment .

Provides:
- Sequence Log-Likelihood & Logit Cross-Entropy with Masking
- Direct Preference Optimization (DPO) Loss, Implicit Rewards & Accuracy
- Generalized Advantage Estimation (GAE-lambda)
- Proximal Policy Optimization (PPO) Clipped Surrogate Loss & KL Tracking
- RLHF Pipeline Coordinator & Trainer Engine
"""

from .log_prob import (
    SequenceLogProbResult,
    compute_sequence_log_probs,
    masked_cross_entropy_loss,
    compute_token_entropy,
)

from .dpo import (
    DPOLossType,
    DPOResult,
    compute_dpo_loss,
    dpo_loss_backward,
)

from .gae import (
    GAEResult,
    compute_gae,
)

from .ppo import (
    PPOResult,
    compute_ppo_loss,
    compute_kl_divergence,
)

from .trainer import (
    RLHFConfig,
    RLHFCoordinator,
    PPORolloutResult,
)

__all__ = [
    "SequenceLogProbResult",
    "compute_sequence_log_probs",
    "masked_cross_entropy_loss",
    "compute_token_entropy",
    "DPOLossType",
    "DPOResult",
    "compute_dpo_loss",
    "dpo_loss_backward",
    "GAEResult",
    "compute_gae",
    "PPOResult",
    "compute_ppo_loss",
    "compute_kl_divergence",
    "RLHFConfig",
    "RLHFCoordinator",
    "PPORolloutResult",
]
