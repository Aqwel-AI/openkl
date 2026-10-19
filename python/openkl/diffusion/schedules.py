"""
OpenKL Discrete Noise Schedules & SDE/ODE Diffusion Integrators (Track M, Phase 267).

Provides variance schedules (Linear, Cosine, Sigmoid, ScaledLinear),
forward diffusion sampling (q_sample), stochastic DDPM and deterministic DDIM steps,
and fused Classifier-Free Guidance (CFG).
"""

from typing import Optional, Union, Any
from ..ndarray import NDArray
try:
    from .. import _openkl
except ImportError:
    import _openkl

ScheduleType = _openkl.ScheduleType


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


class DiffusionSchedule:
    """
    Diffusion variance schedule container holding precomputed alpha/beta tensors.
    """
    def __init__(self, handle: _openkl.DiffusionSchedule):
        self._handle = handle

    @property
    def num_timesteps(self) -> int:
        return int(self._handle.num_timesteps)

    @property
    def betas(self) -> NDArray:
        return NDArray(self._handle.betas)

    @property
    def alphas(self) -> NDArray:
        return NDArray(self._handle.alphas)

    @property
    def alphas_cumprod(self) -> NDArray:
        return NDArray(self._handle.alphas_cumprod)

    @property
    def alphas_cumprod_prev(self) -> NDArray:
        return NDArray(self._handle.alphas_cumprod_prev)

    @property
    def sqrt_alphas_cumprod(self) -> NDArray:
        return NDArray(self._handle.sqrt_alphas_cumprod)

    @property
    def sqrt_one_minus_alphas_cumprod(self) -> NDArray:
        return NDArray(self._handle.sqrt_one_minus_alphas_cumprod)

    @property
    def posterior_variance(self) -> NDArray:
        return NDArray(self._handle.posterior_variance)

    def get_beta(self, t: int) -> float:
        return float(self._handle.get_beta(int(t)))

    def get_alpha(self, t: int) -> float:
        return float(self._handle.get_alpha(int(t)))

    def get_alpha_cumprod(self, t: int) -> float:
        return float(self._handle.get_alpha_cumprod(int(t)))

    def get_alpha_cumprod_prev(self, t: int) -> float:
        return float(self._handle.get_alpha_cumprod_prev(int(t)))


def make_linear_schedule(
    num_timesteps: int = 1000,
    beta_start: float = 1e-4,
    beta_end: float = 0.02
) -> DiffusionSchedule:
    """Standard linear beta schedule (Ho et al., DDPM)."""
    return DiffusionSchedule(_openkl.make_linear_schedule(int(num_timesteps), float(beta_start), float(beta_end)))


def make_cosine_schedule(
    num_timesteps: int = 1000,
    s: float = 0.008,
    max_beta: float = 0.999
) -> DiffusionSchedule:
    """Cosine variance schedule (Nichol & Dhariwal)."""
    return DiffusionSchedule(_openkl.make_cosine_schedule(int(num_timesteps), float(s), float(max_beta)))


def make_sigmoid_schedule(
    num_timesteps: int = 1000,
    start: float = -3.0,
    end: float = 3.0,
    tau: float = 1.0
) -> DiffusionSchedule:
    """Sigmoid variance schedule."""
    return DiffusionSchedule(_openkl.make_sigmoid_schedule(int(num_timesteps), float(start), float(end), float(tau)))


def make_scaled_linear_schedule(
    num_timesteps: int = 1000,
    beta_start: float = 0.00085,
    beta_end: float = 0.012
) -> DiffusionSchedule:
    """Scaled linear variance schedule used in Latent Diffusion / Stable Diffusion."""
    return DiffusionSchedule(_openkl.make_scaled_linear_schedule(int(num_timesteps), float(beta_start), float(beta_end)))


def q_sample(x0: Any, noise: Any, alpha_cumprod: float) -> NDArray:
    """
    Forward diffusion process q(x_t | x_0):
    x_t = sqrt(alpha_cumprod) * x_0 + sqrt(1 - alpha_cumprod) * noise
    """
    h0 = _to_handle(x0, "float32")
    hn = _to_handle(noise, "float32")
    return NDArray(_openkl.q_sample(h0, hn, float(alpha_cumprod)))


def q_sample_batched(x0: Any, noise: Any, alphas_cumprod: Any) -> NDArray:
    """
    Batched forward diffusion sampling with per-sample alpha_cumprod values.
    """
    h0 = _to_handle(x0, "float32")
    hn = _to_handle(noise, "float32")
    ha = _to_handle(alphas_cumprod, "float32")
    return NDArray(_openkl.q_sample_batched(h0, hn, ha))


def ddpm_step(
    x_t: Any,
    eps_pred: Any,
    t: int,
    sched: DiffusionSchedule,
    noise: Optional[Any] = None
) -> NDArray:
    """
    Stochastic DDPM reverse step:
    Reconstructs mean, computes posterior variance, and samples x_{t-1}.
    """
    hx = _to_handle(x_t, "float32")
    he = _to_handle(eps_pred, "float32")
    hn = _to_handle(noise, "float32") if noise is not None else None
    return NDArray(_openkl.ddpm_step(hx, he, int(t), sched._handle, hn))


def ddim_step(
    x_t: Any,
    eps_pred: Any,
    alpha_bar_t: float,
    alpha_bar_prev: float,
    eta: float = 0.0,
    noise: Optional[Any] = None
) -> NDArray:
    """
    Deterministic (eta=0.0) or stochastic DDIM reverse step.
    """
    hx = _to_handle(x_t, "float32")
    he = _to_handle(eps_pred, "float32")
    hn = _to_handle(noise, "float32") if noise is not None else None
    return NDArray(_openkl.ddim_step(hx, he, float(alpha_bar_t), float(alpha_bar_prev), float(eta), hn))


def apply_cfg(
    eps_uncond: Any,
    eps_cond: Any,
    guidance_scale: float
) -> NDArray:
    """
    Classifier-Free Guidance (CFG) fused kernel:
    out = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
    """
    hu = _to_handle(eps_uncond, "float32")
    hc = _to_handle(eps_cond, "float32")
    return NDArray(_openkl.apply_cfg(hu, hc, float(guidance_scale)))
