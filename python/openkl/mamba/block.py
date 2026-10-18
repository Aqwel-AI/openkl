"""
OpenKL MambaBlock (Phase 265).
Modular State-Space Model block supporting sequence forward processing
and single-step autoregressive inference caching.
"""

from typing import Optional, Union, Any, Dict, List
import math
import numpy as np
from ..ndarray import NDArray
from ..nn import Module, Parameter
import openkl.numpy as knp
try:
    from .. import _openkl
except ImportError:
    import _openkl

MambaConfig = _openkl.MambaConfig
MambaWeights = _openkl.MambaWeights


class MambaBlockState:
    """Inference cache for MambaBlock holding rolling convolution and recurrent SSM states."""

    def __init__(self, batch_size: int, d_inner: int, d_state: int, d_conv: int):
        self._c_state = _openkl.MambaBlockState(int(batch_size), int(d_inner), int(d_state), int(d_conv))
        self.conv_state = NDArray(self._c_state.conv_state)
        self.ssm_state = NDArray(self._c_state.ssm_state)

    def reset(self):
        self._c_state.reset()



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


class MambaBlock(Module):
    """
    Mamba State-Space Model block (Phase 265).
    Combines 1D causal depthwise convolution, selective scan (S6), and fused SiLU gating.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: Optional[int] = None,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
        bias: bool = False,
        conv_bias: bool = True
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_conv = int(d_conv)
        self.expand = int(expand)
        self.d_inner = self.expand * self.d_model
        self.dt_rank = int(dt_rank) if dt_rank is not None else math.ceil(self.d_model / 16)

        # C++ config
        self._config = MambaConfig()
        self._config.d_model = self.d_model
        self._config.d_state = self.d_state
        self._config.d_conv = self.d_conv
        self._config.expand = self.expand
        self._config.dt_rank = self.dt_rank
        self._config.bias = bool(bias)
        self._config.conv_bias = bool(conv_bias)
        self._config.dt_min = float(dt_min)
        self._config.dt_max = float(dt_max)
        self._config.dt_init_floor = float(dt_init_floor)

        # Initialize parameters
        # in_proj: [2 * d_inner, d_model]
        std_in = 1.0 / math.sqrt(self.d_model)
        self.in_proj = Parameter(knp.array(np.random.uniform(-std_in, std_in, (2 * self.d_inner, self.d_model)).astype(np.float32)))
        self.in_proj_bias = Parameter(knp.zeros((2 * self.d_inner,), dtype="float32")) if bias else None

        # conv1d: [d_inner, 1, d_conv]
        std_conv = 1.0 / math.sqrt(self.d_conv)
        self.conv1d_weight = Parameter(knp.array(np.random.uniform(-std_conv, std_conv, (self.d_inner, 1, self.d_conv)).astype(np.float32)))
        self.conv1d_bias = Parameter(knp.zeros((self.d_inner,), dtype="float32")) if conv_bias else None

        # x_proj: [dt_rank + 2 * d_state, d_inner]
        std_x = 1.0 / math.sqrt(self.d_inner)
        self.x_proj = Parameter(knp.array(np.random.uniform(-std_x, std_x, (self.dt_rank + 2 * self.d_state, self.d_inner)).astype(np.float32)))

        # dt_proj: [d_inner, dt_rank]
        dt_init_std = self.dt_rank**-0.5 * 0.1
        self.dt_proj = Parameter(knp.array(np.random.uniform(-dt_init_std, dt_init_std, (self.d_inner, self.dt_rank)).astype(np.float32)))
        # dt_proj_bias: log(exp(uniform(dt_min, dt_max)) - 1)
        dt_vals = np.exp(np.random.uniform(np.log(dt_min), np.log(dt_max), size=(self.d_inner,))).astype(np.float32)
        dt_vals = np.clip(dt_vals, a_min=dt_init_floor, a_max=None)
        dt_bias_init = np.log(np.exp(dt_vals) - 1.0)
        self.dt_proj_bias = Parameter(knp.array(dt_bias_init, dtype="float32"))

        # A_log: [d_inner, d_state] with A_n = 1, 2, ..., N
        A = np.repeat(np.arange(1, self.d_state + 1, dtype=np.float32)[None, :], self.d_inner, axis=0)
        self.A_log = Parameter(knp.array(np.log(A), dtype="float32"))

        # D: [d_inner]
        self.D = Parameter(knp.ones((self.d_inner,), dtype="float32"))

        # out_proj: [d_model, d_inner]
        std_out = 1.0 / math.sqrt(self.d_inner)
        self.out_proj = Parameter(knp.array(np.random.uniform(-std_out, std_out, (self.d_model, self.d_inner)).astype(np.float32)))
        self.out_proj_bias = Parameter(knp.zeros((self.d_model,), dtype="float32")) if bias else None

    def _build_c_weights(self) -> _openkl.MambaWeights:
        w = _openkl.MambaWeights()
        w.in_proj = self.in_proj._handle
        w.in_proj_bias = self.in_proj_bias._handle if self.in_proj_bias is not None else None
        w.conv1d_weight = self.conv1d_weight._handle
        w.conv1d_bias = self.conv1d_bias._handle if self.conv1d_bias is not None else None
        w.x_proj = self.x_proj._handle
        w.dt_proj = self.dt_proj._handle
        w.dt_proj_bias = self.dt_proj_bias._handle
        w.A_log = self.A_log._handle
        w.D = self.D._handle
        w.out_proj = self.out_proj._handle
        w.out_proj_bias = self.out_proj_bias._handle if self.out_proj_bias is not None else None
        return w

    def allocate_inference_cache(self, batch_size: int) -> MambaBlockState:
        """Allocate inference states for autoregressive generation."""
        return MambaBlockState(int(batch_size), self.d_inner, self.d_state, self.d_conv)

    def forward(self, hidden_states: Any) -> NDArray:
        """
        Forward pass over sequence of tokens.
        hidden_states: [B, L, d_model]
        Returns: [B, L, d_model]
        """
        h_hs = _to_handle(hidden_states, "float32")
        weights = self._build_c_weights()
        return NDArray(_openkl.mamba_forward(h_hs, self._config, weights))

    def step(self, token_state: Any, block_state: Any) -> NDArray:
        """
        Single-step autoregressive decode for token_state [B, d_model].
        Updates block_state in-place.
        Returns: [B, d_model]
        """
        h_tok = _to_handle(token_state, "float32")
        weights = self._build_c_weights()
        c_state = block_state._c_state if hasattr(block_state, "_c_state") else block_state
        return NDArray(_openkl.mamba_step(h_tok, c_state, self._config, weights))

    def __call__(self, *args, **kwargs) -> NDArray:
        return self.forward(*args, **kwargs)
