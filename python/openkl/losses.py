"""
OpenKL Differentiable Loss Functions: Vectorized, numerically stable losses
with automatic gradient propagation through autograd.
"""

from typing import Any, Union
import numpy as np
import openkl.numpy as knp
from .ndarray import NDArray

def mse_loss(pred: NDArray, target: Any, reduction: str = "mean") -> NDArray:
    """Phase 203: Mean Squared Error Loss."""
    target_arr = knp.asarray(target, dtype=pred.dtype)
    diff = pred - target_arr
    sq = diff * diff
    if reduction == "mean":
        return sq.mean()
    elif reduction == "sum":
        return sq.sum()
    return sq

def huber_loss(pred: NDArray, target: Any, delta: float = 1.0, reduction: str = "mean") -> NDArray:
    """Phase 203: Huber Loss (Smooth L1 Loss)."""
    target_arr = knp.asarray(target, dtype=pred.dtype)
    diff = pred - target_arr
    diff_np = diff.to_numpy()
    abs_diff = np.abs(diff_np)
    huber_np = np.where(abs_diff < delta, 0.5 * (diff_np ** 2), delta * (abs_diff - 0.5 * delta))
    loss = knp.array(huber_np, dtype=pred.dtype, requires_grad=pred.requires_grad)
    if pred.requires_grad:
        # Backward hook for Huber loss
        def backward_huber(grad_output: Any):
            grad_np = np.where(abs_diff < delta, diff_np, delta * np.sign(diff_np))
            g = knp.array(grad_np, dtype=pred.dtype)
            if reduction == "mean":
                g = g.multiply_scalar(1.0 / float(diff.size))
            return grad_output * g
        loss._grad_fn = type("HuberBackward", (), {"inputs": [pred], "backward": lambda s, g: backward_huber(g)})()

    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    return loss

def bce_loss(pred: NDArray, target: Any, eps: float = 1e-12, reduction: str = "mean") -> NDArray:
    """Phase 203: Binary Cross-Entropy Loss."""
    target_arr = knp.asarray(target, dtype=pred.dtype)
    p_np = np.clip(pred.to_numpy(), eps, 1.0 - eps)
    t_np = target_arr.to_numpy()
    loss_np = -(t_np * np.log(p_np) + (1.0 - t_np) * np.log(1.0 - p_np))
    loss = knp.array(loss_np, dtype=pred.dtype, requires_grad=pred.requires_grad)

    if pred.requires_grad:
        def backward_bce(grad_output: Any):
            grad_np = (p_np - t_np) / (p_np * (1.0 - p_np))
            g = knp.array(grad_np, dtype=pred.dtype)
            if reduction == "mean":
                g = g.multiply_scalar(1.0 / float(pred.size))
            return grad_output * g
        loss._grad_fn = type("BCEBackward", (), {"inputs": [pred], "backward": lambda s, g: backward_bce(g)})()

    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    return loss

def cross_entropy_loss(logits: NDArray, target: Any, reduction: str = "mean") -> NDArray:
    """
    Phase 203: Numerically stable Cross-Entropy Loss from unnormalized logits.
    target can be 1D integer class indices or one-hot distributions.
    """
    logits_np = logits.to_numpy()
    target_np = np.asarray(target)

    # Numerically stable log-softmax
    max_l = np.max(logits_np, axis=-1, keepdims=True)
    shifted = logits_np - max_l
    exp_l = np.exp(shifted)
    sum_exp = np.sum(exp_l, axis=-1, keepdims=True)
    log_probs = shifted - np.log(sum_exp)
    probs = exp_l / sum_exp

    N = logits_np.shape[0]
    if target_np.ndim == 1:
        # Integer class indices
        loss_val = -np.mean(log_probs[np.arange(N), target_np.astype(int)])
        grad_np = probs.copy()
        grad_np[np.arange(N), target_np.astype(int)] -= 1.0
        if reduction == "mean":
            grad_np /= float(N)
    else:
        # One-hot or probabilities
        loss_val = -np.mean(np.sum(target_np * log_probs, axis=-1))
        grad_np = (probs - target_np)
        if reduction == "mean":
            grad_np /= float(N)

    loss = knp.array(loss_val, dtype=logits.dtype, requires_grad=logits.requires_grad)
    if logits.requires_grad:
        g_arr = knp.array(grad_np, dtype=logits.dtype)
        loss._grad_fn = type("CrossEntropyBackward", (), {
            "inputs": [logits],
            "backward": lambda s, g: g_arr.multiply_scalar(float(g.item()))
        })()

    return loss

def cosine_similarity(x1: NDArray, x2: Any, dim: int = -1, eps: float = 1e-8) -> NDArray:
    """Phase 203: Vectorized Cosine Similarity."""
    x2_arr = knp.asarray(x2, dtype=x1.dtype)
    dot_prod = (x1 * x2_arr).sum(axis=dim, keepdims=True)
    norm1 = (x1 * x1).sum(axis=dim, keepdims=True).sqrt().add_scalar(eps)
    norm2 = (x2_arr * x2_arr).sum(axis=dim, keepdims=True).sqrt().add_scalar(eps)
    return dot_prod / (norm1 * norm2)
