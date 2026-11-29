"""
OpenKL Compute Subpackage: Hardware acceleration, GPU engines & JIT compilation.
"""
from .jit import *
from .codegen import *
from .multi_gpu import *
from .ndarray import NDArray, from_dlpack

__all__ = ['jit', 'MultiGPUContext', 'NDArray', 'from_dlpack']
