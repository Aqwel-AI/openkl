"""
OpenKL State-Space Models (SSM / Mamba) & Sequence Algebra .

Provides sub-quadratic sequence models:
- Parallel Associative Prefix Scan (Blelloch Algorithm) & First-Order Recurrences
- State-Space Formulation & Continuous-to-Discrete Discretization (ZOH, Bilinear, Euler)
- Hardware-Fused Selective Scan (Mamba S6 Engine) & Single-Step State Update
- Causal 1D Depthwise Convolutions with Ring-Buffer State Retention
- High-Level MambaBlock & End-to-End Autoregressive Inference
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
