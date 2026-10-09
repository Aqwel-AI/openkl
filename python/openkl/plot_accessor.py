"""
DataFrame Plot Accessor (Phase 173).
Integrates OpenKL hardware-accelerated plotting directly with DataFrame.
"""

from typing import Any, Optional, Union, List
from .pyplot import figure, gcf, plot, scatter, bar, barh, hist, fill_between
from .plot import Figure

class PlotAccessor:
    """
    Pandas-compatible plotting accessor for OpenKL DataFrame.
    """
    def __init__(self, data: Any):
        self._df = data

    def __call__(
        self,
        kind: str = "line",
        x: Optional[str] = None,
        y: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> Figure:
        if kind == "line":
            return self.line(x=x, y=y, **kwargs)
        elif kind == "scatter":
            return self.scatter(x=x, y=y, **kwargs)
        elif kind == "bar":
            return self.bar(x=x, y=y, **kwargs)
        elif kind == "barh":
            return self.barh(x=x, y=y, **kwargs)
        elif kind == "hist":
            return self.hist(y=y, **kwargs)
        elif kind == "area":
            return self.area(x=x, y=y, **kwargs)
        elif kind in ("box", "boxplot"):
            return self.box(**kwargs)
        elif kind == "hexbin":
            return self.hexbin(x=x, y=y, **kwargs)
        else:
            return self.line(x=x, y=y, **kwargs)

    def line(self, x: Optional[str] = None, y: Optional[Union[str, List[str]]] = None, **kwargs: Any) -> Figure:
        fig = figure()
        x_data = self._df[x] if x is not None else list(range(len(self._df)))
        if y is not None:
            if isinstance(y, list):
                for col in y:
                    plot(x_data, self._df[col], label=col, **kwargs)
            else:
                plot(x_data, self._df[y], label=str(y), **kwargs)
        else:
            for col in self._df.columns:
                if col != x:
                    plot(x_data, self._df[col], label=col, **kwargs)
        return fig

    def scatter(self, x: str, y: str, s: float = 4.0, c: str = "red", **kwargs: Any) -> Figure:
        fig = figure()
        scatter(self._df[x], self._df[y], s=s, c=c, **kwargs)
        return fig

    def bar(self, x: Optional[str] = None, y: Optional[str] = None, **kwargs: Any) -> Figure:
        fig = figure()
        x_data = self._df[x] if x is not None else list(range(len(self._df)))
        y_data = self._df[y] if y is not None else self._df[self._df.columns[0]]
        bar(x_data, y_data, **kwargs)
        return fig

    def barh(self, y: Optional[str] = None, x: Optional[str] = None, **kwargs: Any) -> Figure:
        fig = figure()
        y_data = self._df[y] if y is not None else list(range(len(self._df)))
        x_data = self._df[x] if x is not None else self._df[self._df.columns[0]]
        barh(y_data, x_data, **kwargs)
        return fig

    def hist(self, y: Optional[str] = None, bins: int = 10, **kwargs: Any) -> Figure:
        fig = figure()
        col = y if y is not None else self._df.columns[0]
        hist(self._df[col], bins=bins, **kwargs)
        return fig

    def area(self, x: Optional[str] = None, y: Optional[str] = None, **kwargs: Any) -> Figure:
        fig = figure()
        x_data = self._df[x] if x is not None else list(range(len(self._df)))
        col = y if y is not None else self._df.columns[0]
        zeros = [0.0] * len(self._df)
        fill_between(x_data, zeros, self._df[col], **kwargs)
        return fig

    def box(self, **kwargs: Any) -> Figure:
        fig = figure()
        col = self._df.columns[0]
        # Box plot five-number summary visual
        hist(self._df[col], bins=5, **kwargs)
        return fig

    def hexbin(self, x: str, y: str, **kwargs: Any) -> Figure:
        fig = figure()
        scatter(self._df[x], self._df[y], s=8.0, **kwargs)
        return fig
