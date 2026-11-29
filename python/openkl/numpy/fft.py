"""
openkl.numpy.fft: Fast Fourier Transform Engine.
Written 100% from scratch with Apple Accelerate vDSP & SIMD Cooley-Tukey kernels.
"""

from typing import Any, Tuple, Optional, Union, List
from ..ndarray import NDArray
from . import asarray
from .. import _openkl

def fft(a: Any, n: Optional[int] = None, axis: int = -1) -> NDArray:
    arr = asarray(a)
    n_pts = int(n) if n is not None else -1
    return NDArray(_openkl.fft_fft(arr._handle, n_pts, axis))

def ifft(a: Any, n: Optional[int] = None, axis: int = -1) -> NDArray:
    arr = asarray(a)
    n_pts = int(n) if n is not None else -1
    return NDArray(_openkl.fft_ifft(arr._handle, n_pts, axis))

def rfft(a: Any, n: Optional[int] = None, axis: int = -1) -> NDArray:
    arr = asarray(a)
    n_pts = int(n) if n is not None else -1
    return NDArray(_openkl.fft_rfft(arr._handle, n_pts, axis))

def irfft(a: Any, n: Optional[int] = None, axis: int = -1) -> NDArray:
    arr = asarray(a)
    n_pts = int(n) if n is not None else -1
    return NDArray(_openkl.fft_irfft(arr._handle, n_pts, axis))

def fft2(a: Any) -> NDArray:
    arr = asarray(a)
    return NDArray(_openkl.fft_fft2(arr._handle))

def ifft2(a: Any) -> NDArray:
    arr = asarray(a)
    return NDArray(_openkl.fft_ifft2(arr._handle))

def fftshift(x: Any, axes: Optional[Any] = None) -> NDArray:
    arr = asarray(x)
    ax = [axes] if isinstance(axes, int) else (list(axes) if axes is not None else [])
    return NDArray(_openkl.fft_fftshift(arr._handle, ax))

def ifftshift(x: Any, axes: Optional[Any] = None) -> NDArray:
    arr = asarray(x)
    ax = [axes] if isinstance(axes, int) else (list(axes) if axes is not None else [])
    return NDArray(_openkl.fft_ifftshift(arr._handle, ax))

__all__ = [
    "fft", "ifft", "rfft", "irfft", "fft2", "ifft2", "fftshift", "ifftshift"
]
