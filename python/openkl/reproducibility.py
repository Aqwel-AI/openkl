"""Cross-Platform Bit-Exact Mathematical Reproducibility Module.

Enforces strict IEEE-754 bit-identical results across diverse hardware,
eliminating FMA drift and non-deterministic scheduling.
"""

from typing import Union, Sequence, Optional
import numpy as np
from ._openkl import BitExactEngine as _NativeBitExactEngine


class ScopedBitExact:
    """Context manager for bit-exact reproducibility."""

    def __init__(self, enable: bool = True):
        self.enable = enable
        self._prev = False

    def __enter__(self):
        engine = _NativeBitExactEngine.instance()
        self._prev = engine.is_enabled()
        engine.set_enabled(self.enable)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        _NativeBitExactEngine.instance().set_enabled(self._prev)


def bit_exact(enable: bool = True) -> ScopedBitExact:
    """Returns a context manager activating bit-exact mathematical reproducibility."""
    return ScopedBitExact(enable)


def is_bit_exact_enabled() -> bool:
    """Returns whether bit-exact mode is currently active."""
    return _NativeBitExactEngine.instance().is_enabled()


def set_bit_exact(enabled: bool):
    """Enables or disables global bit-exact mode."""
    _NativeBitExactEngine.instance().set_enabled(enabled)


def deterministic_sum(arr: Union[np.ndarray, Sequence[float]]) -> float:
    """Computes mathematically deterministic sum using fixed-topology binary reduction tree."""
    arr_np = np.ascontiguousarray(arr, dtype=np.float32)
    return float(_NativeBitExactEngine.deterministic_sum(arr_np))


def deterministic_dot(a: Union[np.ndarray, Sequence[float]], b: Union[np.ndarray, Sequence[float]]) -> float:
    """Computes mathematically deterministic dot product using fixed-topology binary reduction tree."""
    a_np = np.ascontiguousarray(a, dtype=np.float32)
    b_np = np.ascontiguousarray(b, dtype=np.float32)
    return float(_NativeBitExactEngine.deterministic_dot(a_np, b_np))


def deterministic_gemm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Computes mathematically deterministic matrix multiplication C = A x B."""
    a_np = np.ascontiguousarray(a, dtype=np.float32)
    b_np = np.ascontiguousarray(b, dtype=np.float32)
    return _NativeBitExactEngine.deterministic_gemm(a_np, b_np)


def sha256_digest(buffer: Union[np.ndarray, bytes]) -> str:
    """Computes SHA-256 hex digest of raw memory buffer for bit-exact verification."""
    if isinstance(buffer, np.ndarray):
        arr = np.ascontiguousarray(buffer)
        return _NativeBitExactEngine.sha256_digest(arr)
    return _NativeBitExactEngine.sha256_digest(buffer)


def fill_uniform_random(count: int, seed: int = 42, offset: int = 0) -> np.ndarray:
    """Generates deterministic pseudo-random floats using counter-based Philox-4x32 algorithm."""
    return _NativeBitExactEngine.fill_uniform_random(count, seed, offset)
