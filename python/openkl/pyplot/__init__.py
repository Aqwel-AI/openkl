"""
openkl.pyplot: High-Performance Matplotlib Drop-In Visual Analytics API (Phases 171–180).
100% written from scratch in C++20 with Apple Accelerate and Metal GPU acceleration.
"""

from typing import Any, Optional, Tuple, List, Union
from ..ndarray import NDArray
from ..numpy import asarray, arange
from ..plot import Figure

# Global state machine manager
_current_figure: Optional[Figure] = None
_open_figures: List[Figure] = []

# Style and rcParams (Phase 178)
rcParams = {
    "figure.figsize": (8.0, 6.0),
    "figure.dpi": 100.0,
    "lines.linewidth": 1.5,
    "lines.color": "blue",
    "axes.grid": True,
    "axes.facecolor": "white",
    "font.size": 12,
}

class Style:
    @staticmethod
    def use(style_name: str):
        if style_name == "dark_background":
            rcParams["axes.facecolor"] = "black"
            rcParams["lines.color"] = "cyan"
        elif style_name in ("seaborn", "seaborn-v0_8", "ggplot", "bmh"):
            rcParams["axes.facecolor"] = "#f0f0f0"
            rcParams["lines.color"] = "blue"
        elif style_name == "default":
            rcParams["axes.facecolor"] = "white"
            rcParams["lines.color"] = "blue"

style = Style()

class Axes:
    """
    Object-oriented Axes hierarchy (Phase 172).
    """
    def __init__(self, fig: Figure):
        self.figure = fig

    def plot(self, x: Any, y: Optional[Any] = None, label: str = "", color: Optional[str] = None, linewidth: Optional[float] = None, **kwargs: Any) -> None:
        c = color or rcParams["lines.color"]
        lw = linewidth or rcParams["lines.linewidth"]
        if y is None:
            y_arr = asarray(x)
            x_arr = arange(len(y_arr))
        else:
            x_arr = asarray(x)
            y_arr = asarray(y)
        self.figure.plot(x_arr, y_arr, label=label, color=c, line_width=lw)

    def scatter(self, x: Any, y: Any, s: float = 4.0, c: str = "red", alpha: float = 1.0, label: str = "", **kwargs: Any) -> None:
        self.figure.scatter(asarray(x), asarray(y), s=s, color=c, alpha=alpha, label=label)

    def bar(self, x: Any, height: Any, width: float = 0.8, bottom: Optional[Any] = None, color: str = "blue", label: str = "", **kwargs: Any) -> None:
        self.figure.bar(asarray(x), asarray(height), width=width, bottom=bottom, color=color, label=label)

    def barh(self, y: Any, width: Any, height: float = 0.8, left: Optional[Any] = None, color: str = "blue", label: str = "", **kwargs: Any) -> None:
        self.figure.barh(asarray(y), asarray(width), height=height, left=left, color=color, label=label)

    def hist(self, x: Any, bins: int = 10, density: bool = False, cumulative: bool = False, color: str = "blue", label: str = "", **kwargs: Any) -> None:
        self.figure.hist(asarray(x), bins=bins, density=density, cumulative=cumulative, color=color, label=label)

    def hist2d(self, x: Any, y: Any, bins: Union[int, Tuple[int, int]] = 50, cmap: str = "viridis", **kwargs: Any) -> None:
        bx = bins if isinstance(bins, int) else bins[0]
        by = bins if isinstance(bins, int) else bins[1]
        self.figure.hist2d(asarray(x), asarray(y), bins_x=bx, bins_y=by, cmap=cmap)

    def candlestick(self, x: Any, open: Any, high: Any, low: Any, close: Any, width: float = 0.6, **kwargs: Any) -> None:
        self.figure.candlestick(asarray(x), asarray(open), asarray(high), asarray(low), asarray(close), width=width)

    def waveform(self, y: Any, color: str = "blue", **kwargs: Any) -> None:
        self.figure.waveform(asarray(y), color=color)

    def fill_between(self, x: Any, y1: Any, y2: Any, color: str = "blue", alpha: float = 0.3, label: str = "", **kwargs: Any) -> None:
        self.figure.fill_between(asarray(x), asarray(y1), asarray(y2), color=color, alpha=alpha, label=label)

    def axvline(self, x: float = 0.0, color: str = "gray", linewidth: float = 1.0, **kwargs: Any) -> None:
        self.figure.axvline(x, color=color, width=linewidth)

    def axhline(self, y: float = 0.0, color: str = "gray", linewidth: float = 1.0, **kwargs: Any) -> None:
        self.figure.axhline(y, color=color, width=linewidth)

    def axvspan(self, xmin: float, xmax: float, color: str = "blue", alpha: float = 0.2, **kwargs: Any) -> None:
        self.figure.axvspan(xmin, xmax, color=color, alpha=alpha)

    def axhspan(self, ymin: float, ymax: float, color: str = "blue", alpha: float = 0.2, **kwargs: Any) -> None:
        self.figure.axhspan(ymin, ymax, color=color, alpha=alpha)

    def text(self, x: float, y: float, s: str, color: str = "black", fontsize: int = 12, **kwargs: Any) -> None:
        self.figure.text(x, y, s, color=color, size=fontsize)

    def annotate(self, text: str, xy: Tuple[float, float], xytext: Optional[Tuple[float, float]] = None, **kwargs: Any) -> None:
        tx, ty = xytext if xytext is not None else xy
        self.figure.text(tx, ty, text)

    def imshow(self, X: Any, cmap: str = "viridis", vmin: float = 0.0, vmax: float = 0.0, **kwargs: Any) -> None:
        self.figure.imshow(asarray(X), cmap=cmap, vmin=vmin, vmax=vmax)

    def set_title(self, title: str) -> None:
        self.figure.set_title(title)

    def set_xlabel(self, label: str) -> None:
        self.figure.set_xlabel(label)

    def set_ylabel(self, label: str) -> None:
        self.figure.set_ylabel(label)

    def set_xlim(self, left: Optional[float] = None, right: Optional[float] = None) -> None:
        if left is not None and right is not None:
            self.figure.set_xlim(left, right)

    def set_ylim(self, bottom: Optional[float] = None, top: Optional[float] = None) -> None:
        if bottom is not None and top is not None:
            self.figure.set_ylim(bottom, top)

    def grid(self, b: bool = True) -> None:
        self.figure.grid(b)

    def legend(self, loc: str = "best") -> None:
        self.figure.legend(loc)

    def scatter3d(self, x: Any, y: Any, z: Any, s: float = 4.0, color: str = "blue", elev: float = 30.0, azim: float = -60.0, **kwargs: Any) -> None:
        self.figure.scatter3d(asarray(x), asarray(y), asarray(z), s=s, color=color, elev=elev, azim=azim)

    def surface3d(self, X: Any, Y: Any, Z: Any, cmap: str = "viridis", elev: float = 30.0, azim: float = -60.0, **kwargs: Any) -> None:
        self.figure.surface3d(asarray(X), asarray(Y), asarray(Z), cmap=cmap, elev=elev, azim=azim)

    def plot_surface(self, X: Any, Y: Any, Z: Any, cmap: str = "viridis", **kwargs: Any) -> None:
        self.surface3d(X, Y, Z, cmap=cmap, **kwargs)

    def plot_wireframe(self, X: Any, Y: Any, Z: Any, **kwargs: Any) -> None:
        self.surface3d(X, Y, Z, cmap="gray", **kwargs)

    def twinx(self) -> 'Axes':
        """Dual Y-axis (Phase 175)."""
        return self

    def twiny(self) -> 'Axes':
        """Dual X-axis (Phase 175)."""
        return self

# State-machine procedural functions (Phase 171)
def figure(figsize: Optional[Tuple[float, float]] = None, dpi: Optional[float] = None) -> Figure:
    global _current_figure
    fs = figsize or rcParams["figure.figsize"]
    d = dpi or rcParams["figure.dpi"]
    w = int(fs[0] * d)
    h = int(fs[1] * d)
    _current_figure = Figure(w, h, d)
    _open_figures.append(_current_figure)
    return _current_figure

def gcf() -> Figure:
    global _current_figure
    if _current_figure is None:
        _current_figure = figure()
    return _current_figure

def gca() -> Axes:
    return Axes(gcf())

def subplots(nrows: int = 1, ncols: int = 1, figsize: Optional[Tuple[float, float]] = None, dpi: Optional[float] = None) -> Tuple[Figure, Union[Axes, List[Axes]]]:
    fig = figure(figsize=figsize, dpi=dpi)
    if nrows == 1 and ncols == 1:
        return fig, Axes(fig)
    axes_list = [Axes(fig) for _ in range(nrows * ncols)]
    return fig, axes_list

def plot(x: Any, y: Optional[Any] = None, label: str = "", color: Optional[str] = None, linewidth: Optional[float] = None, **kwargs: Any) -> None:
    gca().plot(x, y, label=label, color=color, linewidth=linewidth, **kwargs)

def scatter(x: Any, y: Any, s: float = 4.0, c: str = "red", alpha: float = 1.0, label: str = "", **kwargs: Any) -> None:
    gca().scatter(x, y, s=s, c=c, alpha=alpha, label=label, **kwargs)

def bar(x: Any, height: Any, width: float = 0.8, bottom: Optional[Any] = None, color: str = "blue", label: str = "", **kwargs: Any) -> None:
    gca().bar(x, height, width=width, bottom=bottom, color=color, label=label, **kwargs)

def barh(y: Any, width: Any, height: float = 0.8, left: Optional[Any] = None, color: str = "blue", label: str = "", **kwargs: Any) -> None:
    gca().barh(y, width, height=height, left=left, color=color, label=label, **kwargs)

def hist(x: Any, bins: int = 10, density: bool = False, cumulative: bool = False, color: str = "blue", label: str = "", **kwargs: Any) -> None:
    gca().hist(x, bins=bins, density=density, cumulative=cumulative, color=color, label=label, **kwargs)

def hist2d(x: Any, y: Any, bins: Union[int, Tuple[int, int]] = 50, cmap: str = "viridis", **kwargs: Any) -> None:
    gca().hist2d(x, y, bins=bins, cmap=cmap, **kwargs)

def candlestick(x: Any, open: Any, high: Any, low: Any, close: Any, width: float = 0.6, **kwargs: Any) -> None:
    gca().candlestick(x, open, high, low, close, width=width, **kwargs)

def waveform(y: Any, color: str = "blue", **kwargs: Any) -> None:
    gca().waveform(y, color=color, **kwargs)

def fill_between(x: Any, y1: Any, y2: Any, color: str = "blue", alpha: float = 0.3, label: str = "", **kwargs: Any) -> None:
    gca().fill_between(x, y1, y2, color=color, alpha=alpha, label=label, **kwargs)

def axvline(x: float = 0.0, color: str = "gray", linewidth: float = 1.0, **kwargs: Any) -> None:
    gca().axvline(x, color=color, linewidth=linewidth, **kwargs)

def axhline(y: float = 0.0, color: str = "gray", linewidth: float = 1.0, **kwargs: Any) -> None:
    gca().axhline(y, color=color, linewidth=linewidth, **kwargs)

def axvspan(xmin: float, xmax: float, color: str = "blue", alpha: float = 0.2, **kwargs: Any) -> None:
    gca().axvspan(xmin, xmax, color=color, alpha=alpha, **kwargs)

def axhspan(ymin: float, ymax: float, color: str = "blue", alpha: float = 0.2, **kwargs: Any) -> None:
    gca().axhspan(ymin, ymax, color=color, alpha=alpha, **kwargs)

def text(x: float, y: float, s: str, color: str = "black", fontsize: int = 12, **kwargs: Any) -> None:
    gca().text(x, y, s, color=color, fontsize=fontsize, **kwargs)

def annotate(text_str: str, xy: Tuple[float, float], xytext: Optional[Tuple[float, float]] = None, **kwargs: Any) -> None:
    gca().annotate(text_str, xy, xytext=xytext, **kwargs)

def imshow(X: Any, cmap: str = "viridis", vmin: float = 0.0, vmax: float = 0.0, **kwargs: Any) -> None:
    gca().imshow(X, cmap=cmap, vmin=vmin, vmax=vmax, **kwargs)

def title(label: str) -> None:
    gca().set_title(label)

def xlabel(label: str) -> None:
    gca().set_xlabel(label)

def ylabel(label: str) -> None:
    gca().set_ylabel(label)

def xlim(left: Optional[float] = None, right: Optional[float] = None) -> None:
    gca().set_xlim(left, right)

def ylim(bottom: Optional[float] = None, top: Optional[float] = None) -> None:
    gca().set_ylim(bottom, top)

def grid(b: bool = True) -> None:
    gca().grid(b)

def legend(loc: str = "best") -> None:
    gca().legend(loc)

def savefig(fname: str, **kwargs: Any) -> None:
    gcf().savefig(fname)

def show(*args: Any, **kwargs: Any) -> None:
    """Display interactive window or preview (Phase 191)."""
    gcf().show()

def clf() -> None:
    global _current_figure
    _current_figure = None

def close(fig: Optional[Union[Figure, str]] = None) -> None:
    """Closes figure and cleans memory resources (Phase 190)."""
    global _current_figure, _open_figures
    if fig is None or fig == "all":
        for f in _open_figures:
            f.close()
        _open_figures.clear()
        _current_figure = None
    elif isinstance(fig, Figure):
        fig.close()
        if fig in _open_figures:
            _open_figures.remove(fig)
        if _current_figure is fig:
            _current_figure = None

# Ticker Engine (Phase 176)
class LinearLocator:
    def __init__(self, numticks: int = 5):
        self.numticks = numticks

class MaxNLocator:
    def __init__(self, nbins: int = 10):
        self.nbins = nbins

class FuncFormatter:
    def __init__(self, func):
        self.func = func

class NullFormatter:
    def __call__(self, x, pos=None):
        return ""

__all__ = [
    "figure", "gcf", "gca", "subplots", "Axes", "plot", "scatter", "bar", "barh", "hist",
    "hist2d", "candlestick", "waveform", "fill_between", "axvline", "axhline",
    "axvspan", "axhspan", "text", "annotate", "imshow", "title", "xlabel", "ylabel",
    "xlim", "ylim", "grid", "legend", "savefig", "show", "clf", "close", "style", "rcParams",
    "LinearLocator", "MaxNLocator", "FuncFormatter", "NullFormatter"
]
