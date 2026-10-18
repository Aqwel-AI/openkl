"""
OpenKL In-Browser WebGPU (WGSL) Compute Shaders & Pipeline Engine (Phase 227).
Generates WebGPU WGSL compute shaders, inspects pipeline layout reflection, and executes software simulation.
"""

from typing import Union, Dict, Any, Optional
import openkl._openkl as _C
from openkl.ndarray import NDArray


def generate_gemm_shader(tile_size: int = 16) -> str:
    """Generate high-throughput tiled WebGPU GEMM compute shader in WGSL."""
    return _C.wgsl_generate_tiled_gemm(tile_size)


def generate_elementwise_shader(op: str) -> str:
    """Generate elementwise vector transformation shader in WGSL (e.g. 'relu', 'gelu', 'silu', 'add')."""
    return _C.wgsl_generate_elementwise(op)


def generate_reduction_shader(op: str = "sum") -> str:
    """Generate workgroup tree reduction compute shader in WGSL (e.g. 'sum', 'min', 'max', 'norm2')."""
    return _C.wgsl_generate_reduction(op)


def get_gemm_pipeline_descriptor(M: int, N: int, K: int, tile_size: int = 16) -> _C.WGSLPipelineDescriptor:
    """Calculates bindgroup entries, workgroup dimensions, and dynamic dispatch grid for GEMM."""
    return _C.wgsl_get_gemm_pipeline(M, N, K, tile_size)


def get_elementwise_pipeline_descriptor(length: int, op: str) -> _C.WGSLPipelineDescriptor:
    """Calculates bindgroup entries and dispatch grid for elementwise kernel."""
    return _C.wgsl_get_elementwise_pipeline(length, op)


def get_reduction_pipeline_descriptor(length: int, op: str = "sum") -> _C.WGSLPipelineDescriptor:
    """Calculates bindgroup entries and dispatch grid for tree reduction kernel."""
    return _C.wgsl_get_reduction_pipeline(length, op)


def simulate_gemm(A: Union[NDArray, object], B: Union[NDArray, object],
                  alpha: float = 1.0, beta: float = 0.0) -> NDArray:
    """Software simulation verifying WGSL tiled matrix multiplication."""
    ca = A._handle if isinstance(A, NDArray) else A
    cb = B._handle if isinstance(B, NDArray) else B
    return NDArray(_C.wgsl_simulate_gemm(ca, cb, alpha, beta))


def simulate_elementwise(A: Union[NDArray, object], B: Optional[Union[NDArray, object]] = None,
                         op: str = "add") -> NDArray:
    """Software simulation verifying WGSL elementwise shader evaluation."""
    ca = A._handle if isinstance(A, NDArray) else A
    cb = (B._handle if isinstance(B, NDArray) else B) if B is not None else None
    return NDArray(_C.wgsl_simulate_elementwise(ca, cb, op))


def simulate_reduction(input_arr: Union[NDArray, object], op: str = "sum") -> float:
    """Software simulation verifying WGSL workgroup reduction shader evaluation."""
    ca = input_arr._handle if isinstance(input_arr, NDArray) else input_arr
    return _C.wgsl_simulate_reduction(ca, op)
