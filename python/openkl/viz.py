"""Native Terminal ANSI & WebGPU Interactive Tensor Visualizer Module.

Zero-dependency terminal heatmaps, Unicode sparklines, ASCII histograms,
and interactive browser WebGPU 3D canvas inspection.
"""

from typing import Union, Sequence, Optional, Dict, Any
import numpy as np
from ._openkl import TensorVisualizer as _NativeTensorVisualizer


def compute_stats(tensor: Union[np.ndarray, Sequence[float]]) -> Dict[str, Any]:
    """Computes summary statistics over tensor elements."""
    arr = np.ascontiguousarray(tensor, dtype=np.float32)
    return _NativeTensorVisualizer.compute_stats(arr)


def sparkline(tensor: Union[np.ndarray, Sequence[float]], width: int = 40) -> str:
    """Renders 1D array as a compact Unicode sparkline."""
    arr = np.ascontiguousarray(tensor, dtype=np.float32)
    return _NativeTensorVisualizer.render_sparkline(arr, width)


def heatmap_2d(
    tensor: Union[np.ndarray, Sequence[Sequence[float]]],
    max_rows: int = 24,
    max_cols: int = 80,
    use_color: bool = True
) -> str:
    """Renders 2D matrix as an ANSI truecolor or 256-color heatmap string."""
    arr = np.ascontiguousarray(tensor, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Array must be 2-dimensional for heatmap, got {arr.ndim}D")
    return _NativeTensorVisualizer.render_heatmap_2d(arr, max_rows, max_cols, use_color)


def histogram(
    tensor: Union[np.ndarray, Sequence[float]],
    bins: int = 15,
    bar_width: int = 30
) -> str:
    """Renders distribution histogram with horizontal Unicode bars."""
    arr = np.ascontiguousarray(tensor, dtype=np.float32)
    return _NativeTensorVisualizer.render_histogram(arr, bins, bar_width)


def sparsity(
    tensor: Union[np.ndarray, Sequence[Sequence[float]]],
    max_rows: int = 20,
    max_cols: int = 40
) -> str:
    """Renders sparsity pattern (* for non-zero, . for zero)."""
    arr = np.ascontiguousarray(tensor, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Array must be 2-dimensional for sparsity pattern, got {arr.ndim}D")
    return _NativeTensorVisualizer.render_sparsity(arr, max_rows, max_cols)


def generate_webgpu_html(
    tensor: Union[np.ndarray, Sequence[float]],
    title: str = "OpenKL WebGPU Tensor Visualizer"
) -> str:
    """Generates standalone HTML5 document with embedded WebGPU/WebGL shader viewer."""
    arr = np.ascontiguousarray(tensor, dtype=np.float32)
    return _NativeTensorVisualizer.generate_webgpu_html(arr, title)


def show(
    tensor: Union[np.ndarray, Sequence[float]],
    mode: str = "auto",
    max_rows: int = 24,
    max_cols: int = 80,
    use_color: bool = True
) -> str:
    """Renders and prints terminal visualization of tensor. Returns rendered string."""
    arr = np.ascontiguousarray(tensor, dtype=np.float32)
    if mode == "auto":
        if arr.ndim == 1:
            mode = "sparkline"
        elif arr.ndim == 2:
            mode = "heatmap"
        else:
            mode = "histogram"

    if mode == "sparkline":
        out = sparkline(arr, width=max_cols)
    elif mode == "heatmap":
        if arr.ndim != 2:
            arr_2d = arr.reshape(-1, arr.shape[-1])
        else:
            arr_2d = arr
        out = heatmap_2d(arr_2d, max_rows=max_rows, max_cols=max_cols, use_color=use_color)
    elif mode == "histogram":
        out = histogram(arr, bins=15, bar_width=max_cols // 2)
    elif mode == "sparsity":
        arr_2d = arr if arr.ndim == 2 else arr.reshape(-1, arr.shape[-1])
        out = sparsity(arr_2d, max_rows=max_rows, max_cols=max_cols)
    else:
        raise ValueError(f"Unknown visualization mode: {mode}")

    print(out)
    return out


def explore(
    tensor: Union[np.ndarray, Sequence[float]],
    port: int = 8899,
    title: str = "OpenKL Interactive Tensor Explorer"
) -> str:
    """Generates HTML5 WebGPU interactive viewer markup."""
    return generate_webgpu_html(tensor, title=title)
