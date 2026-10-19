"""
OpenKL High-Level Diffusion Pipeline & Generative Samplers (Track M, Phase 270).

Provides end-to-end generative inference workflows:
- FlowMatchingSampler with high-order ODE integrators and Classifier-Free Guidance (CFG)
- DiffusionSampler with discrete DDIM and DDPM ancestral reverse trajectory sampling
- DiffusionPipeline coordinating text conditioning, latent denoising, and image reconstruction
"""

from typing import Optional, Union, Any, Callable, List
from ..ndarray import NDArray
from .flow import _parse_ode_solver_method
from .schedules import DiffusionSchedule
from .patchify import unpatchify_2d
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


def _wrap_velocity_fn(velocity_fn: Callable[..., Any]):
    def wrapped(x_handle, t: float, cond_handle):
        x_arr = NDArray(x_handle)
        cond_arr = NDArray(cond_handle) if cond_handle is not None else None
        res = velocity_fn(x_arr, float(t), cond_arr)
        return _to_handle(res, dtype="float32")
    return wrapped


def _wrap_eps_fn(eps_fn: Callable[..., Any]):
    def wrapped(x_handle, t: int, cond_handle):
        x_arr = NDArray(x_handle)
        cond_arr = NDArray(cond_handle) if cond_handle is not None else None
        res = eps_fn(x_arr, int(t), cond_arr)
        return _to_handle(res, dtype="float32")
    return wrapped


def _wrap_callback(callback: Optional[Callable[[int, float, NDArray], None]]):
    if callback is None:
        return None
    def wrapped(step: int, t: float, latent_handle):
        callback(int(step), float(t), NDArray(latent_handle))
    return wrapped


class DiffusionPipelineConfig:
    """
    Configuration dataclass for DiffusionPipeline.
    """
    def __init__(
        self,
        height: int = 32,
        width: int = 32,
        channels: int = 3,
        patch_size: int = 2,
        num_inference_steps: int = 20,
        guidance_scale: float = 1.0,
        scheduler_type: str = "flow_matching",
        ode_method: str = "midpoint",
        eta: float = 0.0
    ):
        self.height = int(height)
        self.width = int(width)
        self.channels = int(channels)
        self.patch_size = int(patch_size)
        self.num_inference_steps = int(num_inference_steps)
        self.guidance_scale = float(guidance_scale)
        self.scheduler_type = str(scheduler_type)
        self.ode_method = str(ode_method)
        self.eta = float(eta)

    def to_handle(self) -> _openkl.DiffusionPipelineConfig:
        cfg = _openkl.DiffusionPipelineConfig()
        cfg.height = self.height
        cfg.width = self.width
        cfg.channels = self.channels
        cfg.patch_size = self.patch_size
        cfg.num_inference_steps = self.num_inference_steps
        cfg.guidance_scale = self.guidance_scale
        cfg.scheduler_type = self.scheduler_type
        cfg.ode_method = self.ode_method
        cfg.eta = self.eta
        return cfg


class FlowMatchingSampler:
    """
    Continuous Flow Matching ODE Sampler Engine.
    Integrates from t=0.0 (noise) to t=1.0 (data) using explicit ODE methods.
    """
    def __init__(self, method: Union[str, _openkl.ODESolverMethod] = "midpoint"):
        solver_method = _parse_ode_solver_method(method)
        self._handle = _openkl.FlowMatchingSampler(solver_method)

    @property
    def method(self) -> _openkl.ODESolverMethod:
        return self._handle.method

    @method.setter
    def method(self, m: Union[str, _openkl.ODESolverMethod]):
        self._handle.method = _parse_ode_solver_method(m)

    def sample(
        self,
        x_init: Any,
        num_steps: int,
        velocity_fn: Callable[..., Any],
        guidance_scale: float = 1.0,
        cond: Optional[Any] = None,
        uncond: Optional[Any] = None,
        callback: Optional[Callable[[int, float, NDArray], None]] = None,
        t_start: float = 0.0,
        t_end: float = 1.0
    ) -> NDArray:
        hx = _to_handle(x_init, "float32")
        h_cond = _to_handle(cond, "float32") if cond is not None else None
        h_uncond = _to_handle(uncond, "float32") if uncond is not None else None
        wrapped_fn = _wrap_velocity_fn(velocity_fn)
        wrapped_cb = _wrap_callback(callback)
        return NDArray(self._handle.sample(
            hx, int(num_steps), wrapped_fn, float(guidance_scale),
            h_cond, h_uncond, wrapped_cb, float(t_start), float(t_end)
        ))


class DiffusionSampler:
    """
    Discrete SDE / ODE Diffusion Sampler Engine (DDIM / DDPM).
    """
    def __init__(self):
        self._handle = _openkl.DiffusionSampler()

    def sample_ddim(
        self,
        x_init: Any,
        timesteps: List[int],
        sched: DiffusionSchedule,
        eps_fn: Callable[..., Any],
        guidance_scale: float = 1.0,
        cond: Optional[Any] = None,
        uncond: Optional[Any] = None,
        eta: float = 0.0,
        callback: Optional[Callable[[int, float, NDArray], None]] = None
    ) -> NDArray:
        hx = _to_handle(x_init, "float32")
        h_cond = _to_handle(cond, "float32") if cond is not None else None
        h_uncond = _to_handle(uncond, "float32") if uncond is not None else None
        ts = [int(t) for t in timesteps]
        wrapped_fn = _wrap_eps_fn(eps_fn)
        wrapped_cb = _wrap_callback(callback)
        return NDArray(self._handle.sample_ddim(
            hx, ts, sched._handle, wrapped_fn, float(guidance_scale),
            h_cond, h_uncond, float(eta), wrapped_cb
        ))

    def sample_ddpm(
        self,
        x_init: Any,
        sched: DiffusionSchedule,
        eps_fn: Callable[..., Any],
        guidance_scale: float = 1.0,
        cond: Optional[Any] = None,
        uncond: Optional[Any] = None,
        callback: Optional[Callable[[int, float, NDArray], None]] = None
    ) -> NDArray:
        hx = _to_handle(x_init, "float32")
        h_cond = _to_handle(cond, "float32") if cond is not None else None
        h_uncond = _to_handle(uncond, "float32") if uncond is not None else None
        wrapped_fn = _wrap_eps_fn(eps_fn)
        wrapped_cb = _wrap_callback(callback)
        return NDArray(self._handle.sample_ddpm(
            hx, sched._handle, wrapped_fn, float(guidance_scale),
            h_cond, h_uncond, wrapped_cb
        ))


class DiffusionPipeline:
    """
    End-to-End Generative Diffusion Pipeline.
    Coordinates text/latent conditioning, iterative denoising trajectory,
    and output spatial tensor synthesis.
    """
    def __init__(
        self,
        model_fn: Callable[..., Any],
        config: Optional[DiffusionPipelineConfig] = None,
        schedule: Optional[DiffusionSchedule] = None
    ):
        self.model_fn = model_fn
        self.config = config or DiffusionPipelineConfig()
        self.schedule = schedule
        self.flow_sampler = FlowMatchingSampler(self.config.ode_method)
        self.diff_sampler = DiffusionSampler()

    def __call__(
        self,
        batch_size: int = 1,
        cond: Optional[Any] = None,
        uncond: Optional[Any] = None,
        seed: Optional[int] = None,
        callback: Optional[Callable[[int, float, NDArray], None]] = None
    ) -> NDArray:
        """
        Runs generative generation trajectory:
        1. Allocates initial noise latent
        2. Denoises using configured solver (flow_matching, ddim, ddpm)
        3. Returns generated output tensor
        """
        import numpy as np
        from ..numpy import array as knp_array

        if seed is not None:
            np.random.seed(seed)

        B = int(batch_size)
        C = self.config.channels
        H = self.config.height
        W = self.config.width

        # Initialize Gaussian noise
        noise_np = np.random.randn(B, C, H, W).astype(np.float32)
        x_init = knp_array(noise_np, dtype="float32")

        stype = self.config.scheduler_type.lower()
        if stype in ("flow_matching", "flow", "fm"):
            out = self.flow_sampler.sample(
                x_init=x_init,
                num_steps=self.config.num_inference_steps,
                velocity_fn=self.model_fn,
                guidance_scale=self.config.guidance_scale,
                cond=cond,
                uncond=uncond,
                callback=callback
            )
        elif stype == "ddim":
            if self.schedule is None:
                from .schedules import make_linear_schedule
                self.schedule = make_linear_schedule(1000)
            # Strided timesteps
            total_t = self.schedule.num_timesteps
            steps = self.config.num_inference_steps
            step_size = max(1, total_t // steps)
            timesteps = list(range(total_t - 1, -1, -step_size))
            if timesteps[-1] != 0:
                timesteps.append(0)
            out = self.diff_sampler.sample_ddim(
                x_init=x_init,
                timesteps=timesteps,
                sched=self.schedule,
                eps_fn=self.model_fn,
                guidance_scale=self.config.guidance_scale,
                cond=cond,
                uncond=uncond,
                eta=self.config.eta,
                callback=callback
            )
        elif stype == "ddpm":
            if self.schedule is None:
                from .schedules import make_linear_schedule
                self.schedule = make_linear_schedule(1000)
            out = self.diff_sampler.sample_ddpm(
                x_init=x_init,
                sched=self.schedule,
                eps_fn=self.model_fn,
                guidance_scale=self.config.guidance_scale,
                cond=cond,
                uncond=uncond,
                callback=callback
            )
        else:
            raise ValueError(f"Unknown scheduler_type: {self.config.scheduler_type}")

        return out
