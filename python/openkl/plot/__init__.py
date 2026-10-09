"""
openkl.plot: 60 FPS GPU Hardware-Accelerated Visual Analytics Engine.
Written from scratch in C++20 with Metal/CUDA rasterization pipelines.
"""

from typing import Any
from .. import _openkl
from ..ndarray import NDArray

class Figure:
    def __init__(self, width: int = 800, height: int = 600, dpi: float = 100.0):
        self._fig = _openkl.Figure(width, height, dpi)

    @property
    def framebuffer(self):
        return self._fig.framebuffer

    def plot(self, x: Any, y: Any, label: str = "", color: str = "blue", line_width: float = 1.5):
        xh = x._handle if isinstance(x, NDArray) else x
        yh = y._handle if isinstance(y, NDArray) else y
        self._fig.plot(xh, yh, label, color, line_width)

    def scatter(self, x: Any, y: Any, s: float = 4.0, color: str = "red", alpha: float = 1.0):
        xh = x._handle if isinstance(x, NDArray) else x
        yh = y._handle if isinstance(y, NDArray) else y
        self._fig.scatter(xh, yh, s, color, alpha)

    def set_title(self, title: str):
        self._fig.set_title(title)

    def set_xlabel(self, label: str):
        self._fig.set_xlabel(label)

    def set_ylabel(self, label: str):
        self._fig.set_ylabel(label)

    def grid(self, enable: bool = True):
        self._fig.grid(enable)

    def render(self):
        self._fig.render()

    def to_numpy(self) -> NDArray:
        return NDArray(self._fig.to_numpy())

    def savefig(self, filepath: str):
        self._fig.savefig(filepath)

__all__ = ["Figure"]
