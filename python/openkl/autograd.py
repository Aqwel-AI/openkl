"""
OpenKL Autograd: Bare-Metal Reverse-Mode Automatic Differentiation Engine.
Tracks computation graphs and performs vector-Jacobian products (VJPs) with
zero dependency on external deep learning frameworks.
"""

from typing import Any, List, Optional, Tuple, Union, Set
import math
import numpy as np

_GRAD_ENABLED = True

class no_grad:
    """Context manager that disables gradient calculation."""
    def __enter__(self):
        global _GRAD_ENABLED
        self.prev = _GRAD_ENABLED
        _GRAD_ENABLED = False
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        global _GRAD_ENABLED
        _GRAD_ENABLED = self.prev

class enable_grad:
    """Context manager that enables gradient calculation."""
    def __enter__(self):
        global _GRAD_ENABLED
        self.prev = _GRAD_ENABLED
        _GRAD_ENABLED = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        global _GRAD_ENABLED
        _GRAD_ENABLED = self.prev

def is_grad_enabled() -> bool:
    return _GRAD_ENABLED

def unbroadcast(grad: Any, target_shape: Tuple[int, ...]) -> Any:
    """
    Sum out broadcasted dimensions in grad to match target_shape.
    """
    if grad.shape == target_shape:
        return grad

    # 1. Sum leading extra dimensions if grad has more dimensions
    ndim_diff = grad.ndim - len(target_shape)
    if ndim_diff > 0:
        grad = grad.sum(axis=list(range(ndim_diff)))

    # 2. Sum dimensions of size 1 that were expanded
    axes_to_sum = []
    for i, (g_dim, t_dim) in enumerate(zip(grad.shape, target_shape)):
        if t_dim == 1 and g_dim > 1:
            axes_to_sum.append(i)

    if axes_to_sum:
        grad = grad.sum(axis=axes_to_sum, keepdims=True)

    if grad.shape != target_shape:
        grad = grad.reshape(list(target_shape))

    return grad

class Node:
    """Base class for all backward computation nodes."""
    def __init__(self, *inputs: Any):
        self.inputs = list(inputs)

    def backward(self, grad_output: Any) -> Union[Any, Tuple[Any, ...]]:
        raise NotImplementedError

class AddBackward(Node):
    def backward(self, grad: Any):
        a, b = self.inputs
        grad_a = unbroadcast(grad, a.shape) if a.requires_grad else None
        grad_b = unbroadcast(grad, b.shape) if b.requires_grad else None
        return grad_a, grad_b

class SubBackward(Node):
    def backward(self, grad: Any):
        a, b = self.inputs
        grad_a = unbroadcast(grad, a.shape) if a.requires_grad else None
        grad_b = unbroadcast(grad.multiply_scalar(-1.0), b.shape) if b.requires_grad else None
        return grad_a, grad_b

class MulBackward(Node):
    def backward(self, grad: Any):
        a, b = self.inputs
        grad_a = unbroadcast(grad * b, a.shape) if a.requires_grad else None
        grad_b = unbroadcast(grad * a, b.shape) if b.requires_grad else None
        return grad_a, grad_b

class DivBackward(Node):
    def backward(self, grad: Any):
        a, b = self.inputs
        grad_a = unbroadcast(grad / b, a.shape) if a.requires_grad else None
        if b.requires_grad:
            # -grad * a / (b ** 2)
            grad_b = unbroadcast(grad.multiply_scalar(-1.0) * a / (b * b), b.shape)
        else:
            grad_b = None
        return grad_a, grad_b

class NegBackward(Node):
    def backward(self, grad: Any):
        return grad.multiply_scalar(-1.0)

class MatmulBackward(Node):
    def backward(self, grad: Any):
        a, b = self.inputs
        grad_a = None
        grad_b = None

        if a.requires_grad:
            if b.ndim > 2:
                perm = list(range(b.ndim))
                perm[-1], perm[-2] = perm[-2], perm[-1]
                b_t = b.transpose(perm)
            else:
                b_t = b.transpose()
            grad_a = grad.matmul(b_t)
            grad_a = unbroadcast(grad_a, a.shape)

        if b.requires_grad:
            if a.ndim > 2:
                perm = list(range(a.ndim))
                perm[-1], perm[-2] = perm[-2], perm[-1]
                a_t = a.transpose(perm)
            else:
                a_t = a.transpose()
            grad_b = a_t.matmul(grad)
            grad_b = unbroadcast(grad_b, b.shape)

        return grad_a, grad_b

class SumBackward(Node):
    def __init__(self, a: Any, axes: Any, keepdims: bool):
        super().__init__(a)
        self.axes = axes
        self.keepdims = keepdims

    def backward(self, grad: Any):
        a = self.inputs[0]
        # Expand grad back to a.shape
        import openkl.numpy as knp
        ones = knp.ones(a.shape, dtype=a.dtype)
        if grad.ndim == 0 or (grad.shape == (1,) and len(a.shape) > 1):
            return ones.multiply_scalar(float(grad.item()))
        # Broadcast grad to a.shape
        # If keepdims was False, restore collapsed axes
        if not self.keepdims and self.axes is not None:
            ax_list = [self.axes] if isinstance(self.axes, int) else list(self.axes)
            ax_list = [ax if ax >= 0 else ax + a.ndim for ax in ax_list]
            expanded_shape = list(a.shape)
            for ax in ax_list:
                expanded_shape[ax] = 1
            grad = grad.reshape(expanded_shape)
        return ones * grad

class MeanBackward(Node):
    def __init__(self, a: Any, axes: Any, keepdims: bool):
        super().__init__(a)
        self.axes = axes
        self.keepdims = keepdims

    def backward(self, grad: Any):
        a = self.inputs[0]
        import openkl.numpy as knp
        ones = knp.ones(a.shape, dtype=a.dtype)
        scale = 1.0 / float(a.size)
        if not self.keepdims and self.axes is not None:
            ax_list = [self.axes] if isinstance(self.axes, int) else list(self.axes)
            ax_list = [ax if ax >= 0 else ax + a.ndim for ax in ax_list]
            expanded_shape = list(a.shape)
            collapsed_count = 1
            for ax in ax_list:
                collapsed_count *= a.shape[ax]
                expanded_shape[ax] = 1
            scale = 1.0 / float(collapsed_count)
            grad = grad.reshape(expanded_shape)
        return (ones * grad).multiply_scalar(scale)

class ReshapeBackward(Node):
    def backward(self, grad: Any):
        a = self.inputs[0]
        return grad.reshape(list(a.shape))

class TransposeBackward(Node):
    def __init__(self, a: Any, axes: Optional[List[int]] = None):
        super().__init__(a)
        self.axes = axes

    def backward(self, grad: Any):
        a = self.inputs[0]
        if self.axes is None:
            return grad.transpose()
        # Compute inverse permutation
        inv_axes = [0] * len(self.axes)
        for i, ax in enumerate(self.axes):
            inv_axes[ax] = i
        return grad.transpose(inv_axes)

class ReluBackward(Node):
    def backward(self, grad: Any):
        a = self.inputs[0]
        mask = a.greater_than_scalar(0.0).astype(a.dtype, False)
        return grad * mask

class GeluBackward(Node):
    def backward(self, grad: Any):
        a = self.inputs[0]
        # Exact GELU derivative: 0.5 * (1 + erf(x/sqrt(2))) + (x / sqrt(2*pi)) * exp(-x^2 / 2)
        import openkl.numpy as knp
        x_np = a.to_numpy()
        cdf = 0.5 * (1.0 + np.vectorize(math.erf)(x_np / math.sqrt(2.0)))
        pdf = (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * (x_np ** 2))
        dgelu = cdf + x_np * pdf
        return grad * knp.array(dgelu, dtype=a.dtype)

class SiluBackward(Node):
    def backward(self, grad: Any):
        a = self.inputs[0]
        import openkl.numpy as knp
        x_np = a.to_numpy()
        sig = 1.0 / (1.0 + np.exp(-x_np))
        dsilu = sig * (1.0 + x_np * (1.0 - sig))
        return grad * knp.array(dsilu, dtype=a.dtype)

class SigmoidBackward(Node):
    def __init__(self, a: Any, output: Any):
        super().__init__(a)
        self.output = output

    def backward(self, grad: Any):
        # d/dx sigmoid(x) = s * (1 - s)
        s = self.output
        one_minus_s = s.multiply_scalar(-1.0).add_scalar(1.0)
        return grad * s * one_minus_s

class TanhBackward(Node):
    def __init__(self, a: Any, output: Any):
        super().__init__(a)
        self.output = output

    def backward(self, grad: Any):
        # d/dx tanh(x) = 1 - tanh^2(x)
        t = self.output
        t2 = t * t
        dt = t2.multiply_scalar(-1.0).add_scalar(1.0)
        return grad * dt

class ExpBackward(Node):
    def __init__(self, a: Any, output: Any):
        super().__init__(a)
        self.output = output

    def backward(self, grad: Any):
        return grad * self.output

class LogBackward(Node):
    def backward(self, grad: Any):
        a = self.inputs[0]
        return grad / a

class SqrtBackward(Node):
    def __init__(self, a: Any, output: Any):
        super().__init__(a)
        self.output = output

    def backward(self, grad: Any):
        # d/dx sqrt(x) = 1 / (2 * sqrt(x))
        two_sqrt = self.output.multiply_scalar(2.0)
        return grad / two_sqrt

# =========================================================================
# Phase 304: Relational Algebra & SQL Autograd Nodes
# =========================================================================

class GroupBySumBackward(Node):
    """
    Phase 304: Reverse-mode gradient for GroupBy-Sum.
    d(GroupBySum(X)) / d(X_i) = 1 for the corresponding group.
    """
    def __init__(self, x_input: Any, group_ids: np.ndarray, num_groups: int):
        super().__init__(x_input)
        self.group_ids = np.ascontiguousarray(group_ids, dtype=np.uint64)
        self.num_groups = num_groups

    def backward(self, grad_output: Any):
        x = self.inputs[0]
        if not getattr(x, "requires_grad", False):
            return None

        if hasattr(grad_output, "to_numpy"):
            go_np = np.ascontiguousarray(grad_output.to_numpy(), dtype=np.float32).flatten()
        elif hasattr(grad_output, "numpy"):
            go_np = np.ascontiguousarray(grad_output.numpy(), dtype=np.float32).flatten()
        else:
            go_np = np.ascontiguousarray(grad_output, dtype=np.float32).flatten()

        try:
            from . import _openkl
            grad_in = _openkl.autograd_groupby_sum_backward(self.group_ids, go_np, len(self.group_ids))
        except Exception:
            grad_in = go_np[self.group_ids]

        from .core.series import Series
        if isinstance(x, Series):
            return Series(grad_in, name=x.name)
        from .ndarray import NDArray
        if isinstance(x, NDArray):
            return NDArray(grad_in)
        return grad_in

class GroupByMeanBackward(Node):
    """
    Phase 304: Reverse-mode gradient for GroupBy-Mean.
    d(GroupByMean(X)) / d(X_i) = 1 / group_count[group_id[i]].
    """
    def __init__(self, x_input: Any, group_ids: np.ndarray, group_counts: np.ndarray):
        super().__init__(x_input)
        self.group_ids = np.ascontiguousarray(group_ids, dtype=np.uint64)
        self.group_counts = np.ascontiguousarray(group_counts, dtype=np.int64)

    def backward(self, grad_output: Any):
        x = self.inputs[0]
        if not getattr(x, "requires_grad", False):
            return None

        if hasattr(grad_output, "to_numpy"):
            go_np = np.ascontiguousarray(grad_output.to_numpy(), dtype=np.float32).flatten()
        elif hasattr(grad_output, "numpy"):
            go_np = np.ascontiguousarray(grad_output.numpy(), dtype=np.float32).flatten()
        else:
            go_np = np.ascontiguousarray(grad_output, dtype=np.float32).flatten()

        try:
            from . import _openkl
            grad_in = _openkl.autograd_groupby_mean_backward(self.group_ids, go_np, self.group_counts, len(self.group_ids))
        except Exception:
            denom = np.maximum(self.group_counts[self.group_ids], 1)
            grad_in = go_np[self.group_ids] / denom.astype(np.float32)

        from .core.series import Series
        if isinstance(x, Series):
            return Series(grad_in, name=x.name)
        from .ndarray import NDArray
        if isinstance(x, NDArray):
            return NDArray(grad_in)
        return grad_in

class JoinBackward(Node):
    """
    Phase 304: Reverse-mode gradient for Relational Joins.
    Scatter-adds output gradients back to matching left and right table row positions.
    """
    def __init__(self, left_input: Any, right_input: Any, left_indices: np.ndarray, right_indices: np.ndarray):
        super().__init__(left_input, right_input)
        self.left_indices = np.ascontiguousarray(left_indices, dtype=np.uint64)
        self.right_indices = np.ascontiguousarray(right_indices, dtype=np.uint64)

    def backward(self, grad_output: Any):
        left, right = self.inputs
        if hasattr(grad_output, "to_numpy"):
            go_np = np.ascontiguousarray(grad_output.to_numpy(), dtype=np.float32).flatten()
        elif hasattr(grad_output, "numpy"):
            go_np = np.ascontiguousarray(grad_output.numpy(), dtype=np.float32).flatten()
        else:
            go_np = np.ascontiguousarray(grad_output, dtype=np.float32).flatten()

        left_len = len(left)
        right_len = len(right)

        try:
            from . import _openkl
            grad_l, grad_r = _openkl.autograd_join_inner_backward(
                self.left_indices, self.right_indices, go_np, left_len, right_len
            )
        except Exception:
            grad_l = np.zeros(left_len, dtype=np.float32)
            grad_r = np.zeros(right_len, dtype=np.float32)
            for m in range(len(go_np)):
                g = go_np[m]
                if self.left_indices[m] < left_len:
                    grad_l[self.left_indices[m]] += g
                if self.right_indices[m] < right_len:
                    grad_r[self.right_indices[m]] += g

        from .core.series import Series
        from .ndarray import NDArray
        res_l = None
        if getattr(left, "requires_grad", False):
            res_l = Series(grad_l, name=getattr(left, "name", "left")) if isinstance(left, Series) else (NDArray(grad_l) if isinstance(left, NDArray) else grad_l)
        res_r = None
        if getattr(right, "requires_grad", False):
            res_r = Series(grad_r, name=getattr(right, "name", "right")) if isinstance(right, Series) else (NDArray(grad_r) if isinstance(right, NDArray) else grad_r)
        return res_l, res_r

class FilterBackward(Node):
    """
    Phase 304: Reverse-mode gradient for Hard Filtering.
    Scatter gradients back into the original table rows; unselected rows get gradient 0.
    """
    def __init__(self, x_input: Any, selected_indices: np.ndarray, total_rows: int):
        super().__init__(x_input)
        self.selected_indices = np.ascontiguousarray(selected_indices, dtype=np.uint64)
        self.total_rows = total_rows

    def backward(self, grad_output: Any):
        x = self.inputs[0]
        if not getattr(x, "requires_grad", False):
            return None

        if hasattr(grad_output, "to_numpy"):
            go_np = np.ascontiguousarray(grad_output.to_numpy(), dtype=np.float32).flatten()
        elif hasattr(grad_output, "numpy"):
            go_np = np.ascontiguousarray(grad_output.numpy(), dtype=np.float32).flatten()
        else:
            go_np = np.ascontiguousarray(grad_output, dtype=np.float32).flatten()

        try:
            from . import _openkl
            grad_in = _openkl.autograd_filter_backward(self.selected_indices, go_np, self.total_rows)
        except Exception:
            grad_in = np.zeros(self.total_rows, dtype=np.float32)
            grad_in[self.selected_indices] = go_np

        from .core.series import Series
        if isinstance(x, Series):
            return Series(grad_in, name=x.name)
        from .ndarray import NDArray
        if isinstance(x, NDArray):
            return NDArray(grad_in)
        return grad_in

class SoftFilterBackward(Node):
    """
    Phase 304: Reverse-mode subgradient for Soft Differentiable Filtering.
    y = x * sigmoid(beta * (cond - threshold))
    """
    def __init__(self, x_input: Any, cond_input: Any, weights: np.ndarray, beta: float):
        super().__init__(x_input, cond_input)
        self.weights = np.ascontiguousarray(weights, dtype=np.float32)
        self.beta = float(beta)

    def backward(self, grad_output: Any):
        x, cond = self.inputs
        if hasattr(grad_output, "to_numpy"):
            go_np = np.ascontiguousarray(grad_output.to_numpy(), dtype=np.float32).flatten()
        elif hasattr(grad_output, "numpy"):
            go_np = np.ascontiguousarray(grad_output.numpy(), dtype=np.float32).flatten()
        else:
            go_np = np.ascontiguousarray(grad_output, dtype=np.float32).flatten()

        if hasattr(x, "to_numpy"):
            x_np = np.ascontiguousarray(x.to_numpy(), dtype=np.float32).flatten()
        elif hasattr(x, "numpy"):
            x_np = np.ascontiguousarray(x.numpy(), dtype=np.float32).flatten()
        else:
            x_np = np.ascontiguousarray(x, dtype=np.float32).flatten()

        try:
            from . import _openkl
            gx, gc = _openkl.autograd_soft_filter_backward(go_np, x_np, self.weights, self.beta)
        except Exception:
            w = self.weights
            gx = go_np * w
            gc = go_np * x_np * self.beta * w * (1.0 - w)

        from .core.series import Series
        from .ndarray import NDArray
        res_x = None
        if getattr(x, "requires_grad", False):
            res_x = Series(gx, name=getattr(x, "name", "")) if isinstance(x, Series) else (NDArray(gx) if isinstance(x, NDArray) else gx)
        res_c = None
        if getattr(cond, "requires_grad", False):
            res_c = Series(gc, name=getattr(cond, "name", "")) if isinstance(cond, Series) else (NDArray(gc) if isinstance(cond, NDArray) else gc)
        return res_x, res_c

def backward(root: Any, gradient: Optional[Any] = None) -> None:
    """
    Executes backpropagation starting from root node down the DAG.
    Accumulates vector-Jacobian products into tensor.grad / series.grad attributes.
    Supports both N-D tensors and tabular DataFrame/Series expressions (Phase 304).
    """
    if not getattr(root, "requires_grad", False):
        raise RuntimeError("backward() called on a tensor or series that does not require grad.")

    import openkl.numpy as knp
    from .core.series import Series

    if gradient is None:
        root_size = getattr(root, "size", len(root) if hasattr(root, "__len__") else 1)
        if root_size != 1:
            raise RuntimeError("grad can only be implicitly created for scalar outputs (size 1).")
        if isinstance(root, Series):
            gradient = Series([1.0], dtype=np.float32, name="grad")
        else:
            gradient = knp.ones(root.shape, dtype=root.dtype)
    else:
        if isinstance(root, Series) and not isinstance(gradient, Series):
            gradient = Series(gradient, dtype=np.float32, name="grad")
        elif not isinstance(root, Series):
            gradient = knp.asarray(gradient, dtype=root.dtype)

    # Initialize root grad
    if root.grad is None:
        root.grad = gradient
    else:
        root.grad = root.grad + gradient

    # Build topological ordering via DFS
    topo: List[Any] = []
    visited: Set[int] = set()

    def build_topo(node: Any):
        if id(node) not in visited:
            visited.add(id(node))
            grad_fn = getattr(node, "_grad_fn", None)
            if grad_fn is not None:
                for parent in grad_fn.inputs:
                    build_topo(parent)
                topo.append(node)

    build_topo(root)

    # Reverse topological execution
    for node in reversed(topo):
        grad_fn = getattr(node, "_grad_fn", None)
        if grad_fn is None or node.grad is None:
            continue

        grads = grad_fn.backward(node.grad)
        if not isinstance(grads, (list, tuple)):
            grads = [grads]

        for parent, g in zip(grad_fn.inputs, grads):
            if getattr(parent, "requires_grad", False) and g is not None:
                if parent.grad is None:
                    parent.grad = g
                else:
                    parent.grad = parent.grad + g
