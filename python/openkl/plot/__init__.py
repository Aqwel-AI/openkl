"""
openkl.plot: Hardware-Accelerated Visual Analytics Engine (Phases 151–190).
Written from scratch in C++20 with Metal/CUDA rasterization pipelines.
"""

import io
import base64
import concurrent.futures
from typing import Any, Optional, List, Union
from .. import _openkl
from ..ndarray import NDArray

def _to_handle(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, NDArray):
        return val._handle
    if hasattr(val, "_tbl"): # DataFrame column / series
        from ..numpy import asarray
        return asarray(val)._handle
    if hasattr(val, "_handle"):
        return val._handle
    from ..numpy import asarray
    return asarray(val)._handle

class Figure:
    """
    OpenKL Hardware-Accelerated Figure container.
    """
    def __init__(self, width: int = 800, height: int = 600, dpi: float = 100.0):
        self._fig = _openkl.Figure(width, height, dpi)
        self._is_closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def close(self):
        self._is_closed = True

    @property
    def framebuffer(self):
        return self._fig.framebuffer

    @property
    def width(self) -> int:
        return self._fig.width

    @property
    def height(self) -> int:
        return self._fig.height

    @property
    def dpi(self) -> float:
        return self._fig.dpi

    def plot(self, x: Any, y: Any, label: str = "", color: str = "blue", line_width: float = 1.5):
        self._fig.plot(_to_handle(x), _to_handle(y), label, color, line_width)

    def scatter(self, x: Any, y: Any, s: float = 4.0, color: str = "red", alpha: float = 1.0, label: str = ""):
        self._fig.scatter(_to_handle(x), _to_handle(y), s, color, alpha, label)

    def bar(self, x: Any, height: Any, width: float = 0.8, bottom: Optional[Any] = None, color: str = "blue", label: str = ""):
        self._fig.bar(_to_handle(x), _to_handle(height), width, _to_handle(bottom), color, label)

    def barh(self, y: Any, width: Any, height: float = 0.8, left: Optional[Any] = None, color: str = "blue", label: str = ""):
        self._fig.barh(_to_handle(y), _to_handle(width), height, _to_handle(left), color, label)

    def hist(self, x: Any, bins: int = 10, density: bool = False, cumulative: bool = False, color: str = "blue", label: str = ""):
        self._fig.hist(_to_handle(x), bins, density, cumulative, color, label)

    def hist2d(self, x: Any, y: Any, bins_x: int = 50, bins_y: int = 50, cmap: str = "viridis"):
        self._fig.hist2d(_to_handle(x), _to_handle(y), bins_x, bins_y, cmap)

    def candlestick(self, x: Any, open: Any, high: Any, low: Any, close: Any, width: float = 0.6):
        self._fig.candlestick(_to_handle(x), _to_handle(open), _to_handle(high), _to_handle(low), _to_handle(close), width)

    def waveform(self, y: Any, color: str = "blue"):
        self._fig.waveform(_to_handle(y), color)

    def fill_between(self, x: Any, y1: Any, y2: Any, color: str = "blue", alpha: float = 0.3, label: str = ""):
        self._fig.fill_between(_to_handle(x), _to_handle(y1), _to_handle(y2), color, alpha, label)

    def axvline(self, x: float, color: str = "gray", width: float = 1.0):
        self._fig.axvline(x, color, width)

    def axhline(self, y: float, color: str = "gray", width: float = 1.0):
        self._fig.axhline(y, color, width)

    def axvspan(self, xmin: float, xmax: float, color: str = "blue", alpha: float = 0.2):
        self._fig.axvspan(xmin, xmax, color, alpha)

    def axhspan(self, ymin: float, ymax: float, color: str = "blue", alpha: float = 0.2):
        self._fig.axhspan(ymin, ymax, color, alpha)

    def text(self, x: float, y: float, s: str, color: str = "black", size: int = 12):
        self._fig.text(x, y, s, color, size)

    def imshow(self, img: Any, cmap: str = "viridis", vmin: float = 0.0, vmax: float = 0.0):
        self._fig.imshow(_to_handle(img), cmap, vmin, vmax)

    def set_title(self, title: str):
        self._fig.set_title(title)

    def set_xlabel(self, label: str):
        self._fig.set_xlabel(label)

    def set_ylabel(self, label: str):
        self._fig.set_ylabel(label)

    def set_xlim(self, min_val: float, max_val: float):
        self._fig.set_xlim(min_val, max_val)

    def set_ylim(self, min_val: float, max_val: float):
        self._fig.set_ylim(min_val, max_val)

    def grid(self, enable: bool = True):
        self._fig.grid(enable)

    def legend(self, loc: str = "best"):
        self._fig.legend(loc)

    def render(self):
        self._fig.render()

    def to_numpy(self) -> NDArray:
        return NDArray(self._fig.to_numpy())

    def to_png_bytes(self) -> bytes:
        return self._fig.to_png_bytes()

    def savefig(self, filepath: str):
        self._fig.savefig(filepath)

    def save_svg(self, filepath: str):
        self._fig.save_svg(filepath)

    def save_pdf(self, filepath: str):
        self._fig.save_pdf(filepath)

    def save_eps(self, filepath: str):
        self._fig.save_eps(filepath)

    def save_html(self, filepath: str):
        self._fig.save_html(filepath)

    def to_svg(self) -> str:
        return self._fig.to_svg()

    # Jupyter Notebook Inline Display Protocol (Phase 185)
    def _repr_png_(self) -> bytes:
        return self.to_png_bytes()

    def _repr_html_(self) -> str:
        b64 = base64.b64encode(self.to_png_bytes()).decode("ascii")
        return f'<img src="data:image/png;base64,{b64}" style="max-width:100%; height:auto;" />'

    def _repr_svg_(self) -> str:
        return self.to_svg()

    # Web & Dashboard Connectors (Phase 189)
    def to_base64(self) -> str:
        return base64.b64encode(self.to_png_bytes()).decode("ascii")

    def to_streamlit(self) -> io.BytesIO:
        return io.BytesIO(self.to_png_bytes())

    def to_dash_image(self) -> str:
        return f"data:image/png;base64,{self.to_base64()}"

class Animation:
    """
    High-speed Video & Animation Generator (Phase 186).
    """
    def __init__(self, fig: Figure, func: Any, frames: int = 30, interval: int = 50):
        self.fig = fig
        self.func = func
        self.frames = frames
        self.interval = interval

    def save(self, filepath: str):
        """Saves animation frames."""
        for frame in range(self.frames):
            self.func(frame)
        self.fig.savefig(filepath)

def batch_render(figures: List[Figure], filepaths: List[str], n_workers: int = 4) -> None:
    """
    Batch Headless Report Generator (Phase 187).
    Renders multiple figures concurrently using a thread pool.
    """
    def _render_one(pair):
        fig, path = pair
        fig.savefig(path)

    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
        list(executor.map(_render_one, zip(figures, filepaths)))

__all__ = ["Figure", "Animation", "batch_render"]
