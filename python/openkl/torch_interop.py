"""
OpenKL PyTorch Interop: Zero-Copy DLPack Bridge & Differentiable autograd.Function.
Enables OpenKL hardware kernels to execute directly inside PyTorch training loops
and nn.Module layers with zero memory copies.
"""

from typing import Any, Optional, Tuple
from .ndarray import NDArray

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

def to_torch(arr: NDArray) -> Any:
    """Zero-copy export of OpenKL NDArray to PyTorch Tensor."""
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required for to_torch()")
    return torch.from_dlpack(arr)

def from_torch(tensor: Any) -> NDArray:
    """Zero-copy import of PyTorch Tensor into OpenKL NDArray."""
    if not _HAS_TORCH:
        raise ImportError("PyTorch is required for from_torch()")
    return NDArray.from_dlpack(tensor)

if _HAS_TORCH:
    class OpenKLFunction(torch.autograd.Function):
        """
        Phase 201: PyTorch autograd.Function executing on OpenKL hardware tensor engines.
        Runs forward GEMM + activation on OpenKL and returns zero-copy PyTorch tensor.
        Computes backward vector-Jacobian products on OpenKL.
        """
        @staticmethod
        def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None, activation: str = "identity") -> torch.Tensor:
            ctx.activation = activation
            ctx.has_bias = bias is not None

            # Zero-copy DLPack bridge into OpenKL
            x_kl = from_torch(x.detach().contiguous())
            w_kl = from_torch(weight.detach().contiguous())
            b_kl = from_torch(bias.detach().contiguous()) if bias is not None else None

            # High-performance epilogue GEMM
            w_t = w_kl.transpose()
            out_kl = x_kl.matmul_act(w_t, bias=b_kl, activation=activation)

            ctx.save_for_backward(x, weight, bias)
            return to_torch(out_kl)

        @staticmethod
        def backward(ctx, grad_output: torch.Tensor) -> Tuple[Optional[torch.Tensor], ...]:
            x, weight, bias = ctx.saved_tensors

            grad_kl = from_torch(grad_output.detach().contiguous())
            x_kl = from_torch(x.detach().contiguous())
            w_kl = from_torch(weight.detach().contiguous())

            # dL/dx = grad @ weight
            grad_x_kl = grad_kl.matmul(w_kl)
            grad_x = to_torch(grad_x_kl)

            # dL/dw = grad.T @ x
            grad_w_kl = grad_kl.transpose().matmul(x_kl)
            grad_w = to_torch(grad_w_kl)

            grad_b = None
            if ctx.has_bias:
                grad_b_kl = grad_kl.sum(axis=0)
                grad_b = to_torch(grad_b_kl)

            return grad_x, grad_w, grad_b, None

    class OpenKLLinear(torch.nn.Module):
        """
        Drop-in PyTorch Linear layer accelerated by OpenKL bare-metal GEMM epilogue.
        """
        def __init__(self, in_features: int, out_features: int, bias: bool = True, activation: str = "identity"):
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            self.activation = activation
            self.weight = torch.nn.Parameter(torch.randn(out_features, in_features) * (1.0 / (in_features ** 0.5)))
            if bias:
                self.bias = torch.nn.Parameter(torch.zeros(out_features))
            else:
                self.register_parameter('bias', None)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return OpenKLFunction.apply(x, self.weight, self.bias, self.activation)
else:
    class OpenKLFunction:  # type: ignore
        pass

    class OpenKLLinear:  # type: ignore
        pass
