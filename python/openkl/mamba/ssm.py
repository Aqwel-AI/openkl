"""
OpenKL State-Space Model (SSM) Discretization & Selective Scan (Phases 262–263).
Provides Zero-Order Hold (ZOH), Bilinear Continuous-to-Discrete Transforms,
and the Hardware-Fused Selective Scan (Mamba S6 Engine).
"""

from typing import Optional, Union, Any
from ..ndarray import NDArray
try:
    from .. import _openkl
except ImportError:
    import _openkl

DiscretizeMethod = _openkl.DiscretizeMethod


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


def _parse_discretize_method(m: Union[str, _openkl.DiscretizeMethod]) -> _openkl.DiscretizeMethod:
    if isinstance(m, _openkl.DiscretizeMethod):
        return m
    s = str(m).lower()
    if s in ("zoh", "zero_order_hold"):
        return _openkl.DiscretizeMethod.ZOH
    elif s in ("bilinear", "tustin"):
        return _openkl.DiscretizeMethod.Bilinear
    elif s in ("euler", "forward_euler"):
        return _openkl.DiscretizeMethod.Euler
    return _openkl.DiscretizeMethod.ZOH


# =========================================================================
# Phase 262: State-Space Discretization
# =========================================================================

def discretize_A(
    delta: Any,
    A: Any,
    method: Union[str, _openkl.DiscretizeMethod] = "zoh"
) -> NDArray:
    """
    Discretize continuous state transition matrix A given step sizes delta.
    delta: [B, D, L] or [D]
    A: [D, N]
    Returns: A_bar [B, D, L, N] or [D, N]
    """
    h_delta = _to_handle(delta, "float32")
    h_A = _to_handle(A, "float32")
    dm = _parse_discretize_method(method)
    return NDArray(_openkl.discretize_A(h_delta, h_A, dm))


def discretize_B(
    delta: Any,
    A: Any,
    B: Any
) -> NDArray:
    """
    Discretize continuous input matrix B using Zero-Order Hold.
    delta: [B, D, L]
    A: [D, N]
    B: [B, N, L]
    Returns: B_bar [B, D, L, N]
    """
    h_delta = _to_handle(delta, "float32")
    h_A = _to_handle(A, "float32")
    h_B = _to_handle(B, "float32")
    return NDArray(_openkl.discretize_B(h_delta, h_A, h_B))


# =========================================================================
# Phase 263: Hardware-Fused Selective Scan (Mamba S6 Engine)
# =========================================================================

def selective_scan(
    u: Any,
    delta: Any,
    A: Any,
    B: Any,
    C: Any,
    D: Optional[Any] = None,
    z: Optional[Any] = None,
    delta_softplus: bool = False
) -> NDArray:
    """
    Hardware-fused selective scan keeping hidden states h_t in fast registers without writing
    the 4D intermediate state [B, D, L, N] to DRAM.
    u: [B, D, L]
    delta: [B, D, L]
    A: [D, N]
    B: [B, N, L]
    C: [B, N, L]
    D: [D] (optional)
    z: [B, D, L] (optional gating branch with fused SiLU)
    delta_softplus: bool
    Returns: [B, D, L]
    """
    h_u = _to_handle(u, "float32")
    h_delta = _to_handle(delta, "float32")
    h_A = _to_handle(A, "float32")
    h_B = _to_handle(B, "float32")
    h_C = _to_handle(C, "float32")
    h_D = _to_handle(D, "float32") if D is not None else None
    h_z = _to_handle(z, "float32") if z is not None else None
    return NDArray(_openkl.selective_scan(
        h_u, h_delta, h_A, h_B, h_C, h_D, h_z, bool(delta_softplus)
    ))


def selective_state_update(
    state: NDArray,
    u_t: Any,
    delta_t: Any,
    A: Any,
    B_t: Any,
    C_t: Any,
    D: Optional[Any] = None,
    z_t: Optional[Any] = None,
    delta_softplus: bool = False
) -> NDArray:
    """
    Single-step autoregressive decode kernel updating state [B, D, N] in-place.
    state: [B, D, N] (updated in-place)
    u_t: [B, D]
    delta_t: [B, D]
    A: [D, N]
    B_t: [B, N]
    C_t: [B, N]
    D: [D] (optional)
    z_t: [B, D] (optional)
    Returns: output token y_t [B, D]
    """
    h_u = _to_handle(u_t, "float32")
    h_delta = _to_handle(delta_t, "float32")
    h_A = _to_handle(A, "float32")
    h_B = _to_handle(B_t, "float32")
    h_C = _to_handle(C_t, "float32")
    h_D = _to_handle(D, "float32") if D is not None else None
    h_z = _to_handle(z_t, "float32") if z_t is not None else None
    return NDArray(_openkl.selective_state_update(
        state._handle, h_u, h_delta, h_A, h_B, h_C, h_D, h_z, bool(delta_softplus)
    ))
