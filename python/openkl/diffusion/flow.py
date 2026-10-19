"""
OpenKL Continuous Flow Matching ODE Solvers & OT Displacement Interpolants (Track M, Phase 266).

Provides high-order ODE numerical solvers (Euler, Midpoint, Heun, RK4) and
Optimal Transport (OT) velocity fields for generative modeling (Flux, SD3).
"""

from typing import Optional, Union, Any, Callable
from ..ndarray import NDArray
try:
    from .. import _openkl
except ImportError:
    import _openkl

ODESolverMethod = _openkl.ODESolverMethod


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


def _wrap_model_fn(model_fn: Callable[[NDArray, float], Any]):
    def wrapped(x_handle, t: float):
        res = model_fn(NDArray(x_handle), float(t))
        return _to_handle(res, dtype="float32")
    return wrapped


def _wrap_callback(callback: Optional[Callable[[int, float, NDArray], None]]):
    if callback is None:
        return None
    def wrapped(step: int, t: float, latent_handle):
        callback(int(step), float(t), NDArray(latent_handle))
    return wrapped


def _parse_ode_solver_method(method: Union[str, _openkl.ODESolverMethod]) -> _openkl.ODESolverMethod:
    if isinstance(method, _openkl.ODESolverMethod):
        return method
    m = str(method).lower()
    if m in ("euler", "forward_euler"):
        return _openkl.ODESolverMethod.Euler
    elif m in ("midpoint", "rk2"):
        return _openkl.ODESolverMethod.Midpoint
    elif m in ("heun", "trapezoidal"):
        return _openkl.ODESolverMethod.Heun
    elif m in ("rk4", "runge_kutta_4"):
        return _openkl.ODESolverMethod.RK4
    raise ValueError(f"Unknown ODE solver method: {method} (expected 'euler', 'midpoint', 'heun', or 'rk4')")


def ot_interpolate(x0: Any, x1: Any, t: float) -> NDArray:
    """
    Linear Optimal Transport (OT) displacement interpolant:
    x_t = (1 - t) * x_0 + t * x_1
    """
    h0 = _to_handle(x0, "float32")
    h1 = _to_handle(x1, "float32")
    return NDArray(_openkl.ot_interpolate(h0, h1, float(t)))


def ot_interpolate_batched(x0: Any, x1: Any, t: Any) -> NDArray:
    """
    Batched OT displacement interpolant with per-sample t values.
    """
    h0 = _to_handle(x0, "float32")
    h1 = _to_handle(x1, "float32")
    ht = _to_handle(t, "float32")
    return NDArray(_openkl.ot_interpolate_batched(h0, h1, ht))


def ot_target_velocity(x0: Any, x1: Any) -> NDArray:
    """
    Target velocity along the straight-line OT path:
    v_t = dx_t / dt = x_1 - x_0
    """
    h0 = _to_handle(x0, "float32")
    h1 = _to_handle(x1, "float32")
    return NDArray(_openkl.ot_target_velocity(h0, h1))


def flow_step_euler(x: Any, v: Any, dt: float) -> NDArray:
    """
    1st order forward Euler ODE step:
    x_{t+dt} = x_t + dt * v
    """
    hx = _to_handle(x, "float32")
    hv = _to_handle(v, "float32")
    return NDArray(_openkl.flow_step_euler(hx, hv, float(dt)))


def flow_step_midpoint(
    x: Any,
    t: float,
    dt: float,
    model_fn: Callable[[NDArray, float], Any]
) -> NDArray:
    """
    2nd order explicit Midpoint (RK2) ODE step:
    k1 = v(x_t, t)
    x_mid = x_t + 0.5 * dt * k1
    k2 = v(x_mid, t + 0.5 * dt)
    x_{t+dt} = x_t + dt * k2
    """
    hx = _to_handle(x, "float32")
    wrapped_fn = _wrap_model_fn(model_fn)
    return NDArray(_openkl.flow_step_midpoint(hx, float(t), float(dt), wrapped_fn))


def flow_step_heun(
    x: Any,
    t: float,
    dt: float,
    model_fn: Callable[[NDArray, float], Any]
) -> NDArray:
    """
    2nd order Heun (improved Euler) ODE step:
    k1 = v(x_t, t)
    x_tilde = x_t + dt * k1
    k2 = v(x_tilde, t + dt)
    x_{t+dt} = x_t + 0.5 * dt * (k1 + k2)
    """
    hx = _to_handle(x, "float32")
    wrapped_fn = _wrap_model_fn(model_fn)
    return NDArray(_openkl.flow_step_heun(hx, float(t), float(dt), wrapped_fn))


def flow_step_rk4(
    x: Any,
    t: float,
    dt: float,
    model_fn: Callable[[NDArray, float], Any]
) -> NDArray:
    """
    4th order Runge-Kutta (RK4) ODE step:
    k1 = v(x, t)
    k2 = v(x + 0.5*dt*k1, t + 0.5*dt)
    k3 = v(x + 0.5*dt*k2, t + 0.5*dt)
    k4 = v(x + dt*k3, t + dt)
    x_{t+dt} = x + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)
    """
    hx = _to_handle(x, "float32")
    wrapped_fn = _wrap_model_fn(model_fn)
    return NDArray(_openkl.flow_step_rk4(hx, float(t), float(dt), wrapped_fn))


def flow_integrate(
    x_init: Any,
    num_steps: int,
    model_fn: Callable[[NDArray, float], Any],
    method: Union[str, _openkl.ODESolverMethod] = "midpoint",
    t_start: float = 0.0,
    t_end: float = 1.0,
    callback: Optional[Callable[[int, float, NDArray], None]] = None
) -> NDArray:
    """
    Full trajectory continuous flow integration from t_start to t_end.
    """
    hx = _to_handle(x_init, "float32")
    solver_method = _parse_ode_solver_method(method)
    wrapped_fn = _wrap_model_fn(model_fn)
    wrapped_cb = _wrap_callback(callback)
    return NDArray(_openkl.flow_integrate(
        hx, int(num_steps), wrapped_fn, solver_method, float(t_start), float(t_end), wrapped_cb
    ))
