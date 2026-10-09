"""
openkl.pyplot: High-Performance Matplotlib Drop-In Visual Analytics API.
"""

from typing import Any, Optional
from ..ndarray import NDArray
from ..numpy import asarray
from ..plot import Figure

_current_figure: Optional[Figure] = None

def figure(figsize: tuple = (8, 6), dpi: float = 100.0) -> Figure:
    global _current_figure
    w = int(figsize[0] * dpi)
    h = int(figsize[1] * dpi)
    _current_figure = Figure(w, h, dpi)
    return _current_figure

def gcf() -> Figure:
    global _current_figure
    if _current_figure is None:
        _current_figure = Figure(800, 600, 100.0)
    return _current_figure

def plot(x: Any, y: Optional[Any] = None, label: str = "", color: str = "blue", linewidth: float = 1.5, **kwargs: Any) -> None:
    fig = gcf()
    if y is None:
        y_arr = asarray(x)
        from ..numpy import arange
        x_arr = arange(len(y_arr))
    else:
        x_arr = asarray(x)
        y_arr = asarray(y)
    fig.plot(x_arr._handle, y_arr._handle, label, color, linewidth)

def scatter(x: Any, y: Any, s: float = 4.0, c: str = "red", alpha: float = 1.0, **kwargs: Any) -> None:
    fig = gcf()
    x_arr = asarray(x)
    y_arr = asarray(y)
    fig.scatter(x_arr._handle, y_arr._handle, s, c, alpha)

def title(label: str) -> None:
    gcf().set_title(label)

def xlabel(label: str) -> None:
    gcf().set_xlabel(label)

def ylabel(label: str) -> None:
    gcf().set_ylabel(label)

def grid(b: bool = True) -> None:
    gcf().grid(b)

def savefig(fname: str, **kwargs: Any) -> None:
    gcf().savefig(fname)

def clf() -> None:
    global _current_figure
    _current_figure = None

__all__ = [
    "figure", "gcf", "plot", "scatter", "title", "xlabel", "ylabel", "grid", "savefig", "clf"
]
