"""
OpenKL State-Space Models (SSM / Mamba) & Sequence Algebra (Track L, Phases 261–265).

Provides sub-quadratic sequence models:
- Phase 261: Parallel Associative Prefix Scan (Blelloch Algorithm) & First-Order Recurrences
- Phase 262: State-Space Formulation & Continuous-to-Discrete Discretization (ZOH, Bilinear, Euler)
- Phase 263: Hardware-Fused Selective Scan (Mamba S6 Engine) & Single-Step State Update
- Phase 264: Causal 1D Depthwise Convolutions with Ring-Buffer State Retention
- Phase 265: High-Level MambaBlock & End-to-End Autoregressive Inference
"""

from .scan import (
    ScanOp,
    parallel_prefix_scan,
    parallel_associative_recurrence,
    causal_conv1d,
    causal_conv1d_update,
)

from .ssm import (
    DiscretizeMethod,
    discretize_A,
    discretize_B,
    selective_scan,
    selective_state_update,
)

from .block import (
    MambaConfig,
    MambaWeights,
    MambaBlockState,
    MambaBlock,
)

__all__ = [
    # Scan & Recurrence
    "ScanOp",
    "parallel_prefix_scan",
    "parallel_associative_recurrence",
    "causal_conv1d",
    "causal_conv1d_update",
    # SSM & Discretization
    "DiscretizeMethod",
    "discretize_A",
    "discretize_B",
    "selective_scan",
    "selective_state_update",
    # Block & Model
    "MambaConfig",
    "MambaWeights",
    "MambaBlockState",
    "MambaBlock",
]
