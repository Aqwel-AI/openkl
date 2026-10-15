"""
OpenKL Optimizers: Hardware-accelerated optimizers with decoupled weight decay,
momentum, and adaptive moment tracking.
"""

from typing import List, Tuple, Any, Dict
import numpy as np
import openkl.numpy as knp
from .ndarray import NDArray

class Optimizer:
    """Base class for all OpenKL optimizers."""
    def __init__(self, params: List[NDArray]):
        self.params = [p for p in params if p.requires_grad]

    def zero_grad(self) -> None:
        """Clear gradients for all parameters."""
        for p in self.params:
            p.zero_grad()

    def step(self) -> None:
        raise NotImplementedError

class SGD(Optimizer):
    """Phase 204: Stochastic Gradient Descent with Momentum & Weight Decay."""
    def __init__(self, params: List[NDArray], lr: float = 0.01, momentum: float = 0.9, weight_decay: float = 0.0):
        super().__init__(params)
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.velocities: Dict[int, np.ndarray] = {}

    def step(self) -> None:
        for p in self.params:
            if p.grad is None:
                continue

            param_data = p.to_numpy()
            grad_data = p.grad.to_numpy()

            if self.weight_decay != 0.0:
                grad_data = grad_data + self.weight_decay * param_data

            pid = id(p)
            if self.momentum != 0.0:
                if pid not in self.velocities:
                    self.velocities[pid] = np.zeros_like(param_data)
                v = self.momentum * self.velocities[pid] + grad_data
                self.velocities[pid] = v
                update = v
            else:
                update = grad_data

            param_data -= self.lr * update
            # Write updated weights back into OpenKL buffer
            updated_arr = knp.array(param_data, dtype=p.dtype)
            p._handle = updated_arr._handle

class AdamW(Optimizer):
    """Phase 204: AdamW Optimizer with Decoupled Weight Decay."""
    def __init__(self, params: List[NDArray], lr: float = 1e-3, betas: Tuple[float, float] = (0.9, 0.999), eps: float = 1e-8, weight_decay: float = 0.01):
        super().__init__(params)
        self.lr = float(lr)
        self.beta1, self.beta2 = betas
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.m: Dict[int, np.ndarray] = {}
        self.v: Dict[int, np.ndarray] = {}
        self.step_count = 0

    def step(self) -> None:
        self.step_count += 1
        t = self.step_count
        bias_corr1 = 1.0 - (self.beta1 ** t)
        bias_corr2 = 1.0 - (self.beta2 ** t)

        for p in self.params:
            if p.grad is None:
                continue

            param_data = p.to_numpy()
            grad_data = p.grad.to_numpy()
            pid = id(p)

            # Decoupled weight decay
            if self.weight_decay != 0.0:
                param_data -= self.lr * self.weight_decay * param_data

            if pid not in self.m:
                self.m[pid] = np.zeros_like(param_data)
                self.v[pid] = np.zeros_like(param_data)

            m = self.m[pid]
            v = self.v[pid]

            # Update biased 1st and 2nd moment estimates
            m = self.beta1 * m + (1.0 - self.beta1) * grad_data
            v = self.beta2 * v + (1.0 - self.beta2) * (grad_data ** 2)
            self.m[pid] = m
            self.v[pid] = v

            # Bias-corrected moments
            m_hat = m / bias_corr1
            v_hat = v / bias_corr2

            param_data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

            updated_arr = knp.array(param_data, dtype=p.dtype)
            p._handle = updated_arr._handle

class Lion(Optimizer):
    """Phase 204: Lion Optimizer (EvoLved Sign Momentum from Google Brain)."""
    def __init__(self, params: List[NDArray], lr: float = 1e-4, betas: Tuple[float, float] = (0.9, 0.99), weight_decay: float = 0.01):
        super().__init__(params)
        self.lr = float(lr)
        self.beta1, self.beta2 = betas
        self.weight_decay = float(weight_decay)
        self.m: Dict[int, np.ndarray] = {}

    def step(self) -> None:
        for p in self.params:
            if p.grad is None:
                continue

            param_data = p.to_numpy()
            grad_data = p.grad.to_numpy()
            pid = id(p)

            if pid not in self.m:
                self.m[pid] = np.zeros_like(param_data)

            m = self.m[pid]

            # Compute update direction via sign(c_t)
            c = self.beta1 * m + (1.0 - self.beta1) * grad_data
            step_dir = np.sign(c)

            if self.weight_decay != 0.0:
                step_dir = step_dir + self.weight_decay * param_data

            param_data -= self.lr * step_dir

            # Update momentum buffer
            self.m[pid] = self.beta2 * m + (1.0 - self.beta2) * grad_data

            updated_arr = knp.array(param_data, dtype=p.dtype)
            p._handle = updated_arr._handle
