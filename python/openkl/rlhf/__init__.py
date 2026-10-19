"""
OpenKL Reinforcement Learning from Human Feedback (RLHF), DPO & Alignment (Track O, Phases 276–280).

Provides:
- Phase 276: Sequence Log-Likelihood & Logit Cross-Entropy with Masking
- Phase 277: Direct Preference Optimization (DPO) Loss, Implicit Rewards & Accuracy
- Phase 278: Generalized Advantage Estimation (GAE-lambda)
- Phase 279: Proximal Policy Optimization (PPO) Clipped Surrogate Loss & KL Tracking
- Phase 280: RLHF Pipeline Coordinator & Trainer Engine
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
    # Phase 276
    "SequenceLogProbResult",
    "compute_sequence_log_probs",
    "masked_cross_entropy_loss",
    "compute_token_entropy",
    # Phase 277
    "DPOLossType",
    "DPOResult",
    "compute_dpo_loss",
    "dpo_loss_backward",
    # Phase 278
    "GAEResult",
    "compute_gae",
    # Phase 279
    "PPOResult",
    "compute_ppo_loss",
    "compute_kl_divergence",
    # Phase 280
    "RLHFConfig",
    "RLHFCoordinator",
    "PPORolloutResult",
]
