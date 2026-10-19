"""
OpenKL Sequence Log-Likelihood & Logit Cross-Entropy with Masking (Track O, Phase 276).
"""

from typing import Optional, Any
from ..ndarray import NDArray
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


class SequenceLogProbResult:
    """Container for sequence log probability evaluation results."""
    def __init__(self, handle):
        self._handle = handle

    @property
    def token_log_probs(self) -> NDArray:
        return NDArray(self._handle.token_log_probs)

    @property
    def sequence_log_prob(self) -> NDArray:
        return NDArray(self._handle.sequence_log_prob)

    @property
    def sequence_lengths(self) -> NDArray:
        return NDArray(self._handle.sequence_lengths)

    @property
    def average_entropy(self) -> NDArray:
        return NDArray(self._handle.average_entropy)

    def __repr__(self) -> str:
        return f"SequenceLogProbResult(batch_size={self.sequence_log_prob.shape[0]})"


def compute_sequence_log_probs(
    logits: Any,
    targets: Any,
    mask: Optional[Any] = None,
    label_smoothing: float = 0.0
) -> SequenceLogProbResult:
    """
    Compute token and sequence log-probabilities with optional masking and label smoothing.
    
    Args:
        logits: Unnormalized logits tensor [B, L, V]
        targets: Target token IDs [B, L]
        mask: Optional binary attention/padding mask [B, L]
        label_smoothing: Epsilon for label smoothing (default: 0.0)
        
    Returns:
        SequenceLogProbResult with token_log_probs, sequence_log_prob, sequence_lengths, average_entropy
    """
    h_log = _to_handle(logits, "float32")
    h_tar = _to_handle(targets, "int32")
    h_msk = _to_handle(mask, "float32") if mask is not None else None
    res = _openkl.compute_sequence_log_probs(h_log, h_tar, h_msk, float(label_smoothing))
    return SequenceLogProbResult(res)


def masked_cross_entropy_loss(
    logits: Any,
    targets: Any,
    mask: Optional[Any] = None,
    label_smoothing: float = 0.0
) -> NDArray:
    """
    Compute selective token masking cross-entropy loss:
    Loss = - sum(log_prob * mask) / sum(mask)
    """
    h_log = _to_handle(logits, "float32")
    h_tar = _to_handle(targets, "int32")
    h_msk = _to_handle(mask, "float32") if mask is not None else None
    res = _openkl.masked_cross_entropy_loss(h_log, h_tar, h_msk, float(label_smoothing))
    return NDArray(res)


def compute_token_entropy(logits: Any) -> NDArray:
    """
    Compute per-token Shannon entropy H(p) = - sum(p * log p) across vocabulary.
    
    Args:
        logits: Logits tensor [B, L, V]
        
    Returns:
        Entropy tensor [B, L]
    """
    h_log = _to_handle(logits, "float32")
    res = _openkl.compute_token_entropy(h_log)
    return NDArray(res)
