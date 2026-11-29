"""
OpenKL Diffusion Models, Flow Matching & Generative Tensor Operations .

Provides:
- Continuous Flow Matching ODE Solvers (Euler, Midpoint, Heun, RK4) & OT Interpolants
- Discrete Noise Schedules (Linear, Cosine, Sigmoid, ScaledLinear) & SDE/ODE Integrators (DDPM, DDIM, CFG)
- Spatial Multi-Head Cross/Self-Attention & adaLN-Zero LayerNorm Modulation
- 2D Image & 3D Video Tubelet Patchification (PatchEmbed / Unpatchify)
- High-Level Generative Pipeline & Samplers (FlowMatchingSampler, DiffusionSampler, DiffusionPipeline)
"""

from .flow import (
    ODESolverMethod,
    ot_interpolate,
    ot_interpolate_batched,
    ot_target_velocity,
    flow_step_euler,
    flow_step_midpoint,
    flow_step_heun,
    flow_step_rk4,
    flow_integrate,
)

from .schedules import (
    ScheduleType,
    DiffusionSchedule,
    make_linear_schedule,
    make_cosine_schedule,
    make_sigmoid_schedule,
    make_scaled_linear_schedule,
    q_sample,
    q_sample_batched,
    ddpm_step,
    ddim_step,
    apply_cfg,
)

from .attention import (
    adaln_modulate,
    adaln_scale_shift,
    gated_residual,
    spatial_cross_attention,
    spatial_self_attention,
)

from .patchify import (
    patchify_2d,
    unpatchify_2d,
    patchify_3d,
    unpatchify_3d,
    patch_embed,
)

from .pipeline import (
    DiffusionPipelineConfig,
    FlowMatchingSampler,
    DiffusionSampler,
    DiffusionPipeline,
)

__all__ = [
    # Flow Matching
    "ODESolverMethod",
    "ot_interpolate",
    "ot_interpolate_batched",
    "ot_target_velocity",
    "flow_step_euler",
    "flow_step_midpoint",
    "flow_step_heun",
    "flow_step_rk4",
    "flow_integrate",
    # Schedules & SDE/ODE
    "ScheduleType",
    "DiffusionSchedule",
    "make_linear_schedule",
    "make_cosine_schedule",
    "make_sigmoid_schedule",
    "make_scaled_linear_schedule",
    "q_sample",
    "q_sample_batched",
    "ddpm_step",
    "ddim_step",
    "apply_cfg",
    # Attention & adaLN
    "adaln_modulate",
    "adaln_scale_shift",
    "gated_residual",
    "spatial_cross_attention",
    "spatial_self_attention",
    # Patchify
    "patchify_2d",
    "unpatchify_2d",
    "patchify_3d",
    "unpatchify_3d",
    "patch_embed",
    # Pipeline & Samplers
    "DiffusionPipelineConfig",
    "FlowMatchingSampler",
    "DiffusionSampler",
    "DiffusionPipeline",
]
