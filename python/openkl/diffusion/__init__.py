"""
OpenKL Diffusion Models, Flow Matching & Generative Tensor Operations (Track M, Phases 266–270).

Provides:
- Phase 266: Continuous Flow Matching ODE Solvers (Euler, Midpoint, Heun, RK4) & OT Interpolants
- Phase 267: Discrete Noise Schedules (Linear, Cosine, Sigmoid, ScaledLinear) & SDE/ODE Integrators (DDPM, DDIM, CFG)
- Phase 268: Spatial Multi-Head Cross/Self-Attention & adaLN-Zero LayerNorm Modulation
- Phase 269: 2D Image & 3D Video Tubelet Patchification (PatchEmbed / Unpatchify)
- Phase 270: High-Level Generative Pipeline & Samplers (FlowMatchingSampler, DiffusionSampler, DiffusionPipeline)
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
    # Phase 266: Flow Matching
    "ODESolverMethod",
    "ot_interpolate",
    "ot_interpolate_batched",
    "ot_target_velocity",
    "flow_step_euler",
    "flow_step_midpoint",
    "flow_step_heun",
    "flow_step_rk4",
    "flow_integrate",
    # Phase 267: Schedules & SDE/ODE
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
    # Phase 268: Attention & adaLN
    "adaln_modulate",
    "adaln_scale_shift",
    "gated_residual",
    "spatial_cross_attention",
    "spatial_self_attention",
    # Phase 269: Patchify
    "patchify_2d",
    "unpatchify_2d",
    "patchify_3d",
    "unpatchify_3d",
    "patch_embed",
    # Phase 270: Pipeline & Samplers
    "DiffusionPipelineConfig",
    "FlowMatchingSampler",
    "DiffusionSampler",
    "DiffusionPipeline",
]
