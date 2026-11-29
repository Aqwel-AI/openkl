"""
Vectorized Fixed-Point Decimal & Currency Analytics Engine (openkl.decimal).
Zero-drift financial calculations, banker's rounding, and high-precision currency operations.
"""

from typing import Union, List, Optional
import numpy as np

try:
    from .. import _openkl
except ImportError:
    import _openkl

RoundingMode = _openkl.RoundingMode
NativeDecimal128 = _openkl.NativeDecimal128

def _parse_rounding_mode(mode: Union[str, RoundingMode]) -> RoundingMode:
    if isinstance(mode, RoundingMode):
        return mode
    if not isinstance(mode, str):
        return RoundingMode.HalfEven
    m = mode.strip().lower().replace("_", "").replace("-", "")
    mapping = {
        "halfeven": RoundingMode.HalfEven,
        "bankers": RoundingMode.HalfEven,
        "halfup": RoundingMode.HalfUp,
        "down": RoundingMode.Down,
        "truncate": RoundingMode.Down,
        "up": RoundingMode.Up,
        "floor": RoundingMode.Floor,
        "ceil": RoundingMode.Ceil,
        "ceiling": RoundingMode.Ceil
    }
    return mapping.get(m, RoundingMode.HalfEven)

def _parse_device(dev_str):
    if isinstance(dev_str, _openkl.DeviceType):
        return dev_str
    if not isinstance(dev_str, str):
        return _openkl.DeviceType.CPU
    d = dev_str.lower()
    if d == "cpu":
        return _openkl.DeviceType.CPU
    elif d == "metal":
        return _openkl.DeviceType.Metal
    elif d == "cuda":
        return _openkl.DeviceType.CUDA
    return _openkl.DeviceType.CPU

class Decimal:
    """
    Fixed-point 128-bit Decimal representation for exact financial precision.
    """
    def __init__(self, val: Union[str, int, float, NativeDecimal128, "Decimal"] = 0, precision: int = 38, scale: Optional[int] = None):
        if isinstance(val, Decimal):
            self._native = val._native
        elif isinstance(val, NativeDecimal128):
            self._native = val
        elif isinstance(val, str):
            s = scale if scale is not None else (len(val.split('.')[1]) if '.' in val else 0)
            self._native = NativeDecimal128.from_string(val, s, precision)
        elif isinstance(val, float):
            s = scale if scale is not None else 2
            self._native = NativeDecimal128.from_double(val, s, precision)
        elif isinstance(val, int):
            s = scale if scale is not None else 0
            self._native = NativeDecimal128(val, precision, s)
        else:
            v_str = str(val)
            s = scale if scale is not None else (len(v_str.split('.')[1]) if '.' in v_str else 0)
            self._native = NativeDecimal128.from_string(v_str, s, precision)

    @property
    def precision(self) -> int:
        return self._native.precision

    @property
    def scale(self) -> int:
        return self._native.scale

    def to_string(self) -> str:
        return self._native.to_string()

    def to_double(self) -> float:
        return self._native.to_double()

    def format_currency(self, symbol: str = "$", decimals: int = 2, grouping: bool = True) -> str:
        return self._native.format_currency(symbol, decimals, grouping)

    def round(self, decimals: int, mode: Union[str, RoundingMode] = "half_even") -> "Decimal":
        return Decimal(self._native.round(decimals, _parse_rounding_mode(mode)))

    def rescale(self, new_scale: int, mode: Union[str, RoundingMode] = "half_even") -> "Decimal":
        return Decimal(self._native.rescale(new_scale, _parse_rounding_mode(mode)))

    def __add__(self, other):
        o = other if isinstance(other, Decimal) else Decimal(other, self.precision, self.scale)
        return Decimal(self._native + o._native)

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        o = other if isinstance(other, Decimal) else Decimal(other, self.precision, self.scale)
        return Decimal(self._native - o._native)

    def __rsub__(self, other):
        o = other if isinstance(other, Decimal) else Decimal(other, self.precision, self.scale)
        return Decimal(o._native - self._native)

    def __mul__(self, other):
        o = other if isinstance(other, Decimal) else Decimal(other, self.precision, self.scale)
        return Decimal(self._native * o._native)

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        o = other if isinstance(other, Decimal) else Decimal(other, self.precision, self.scale)
        return Decimal(self._native / o._native)

    def __rtruediv__(self, other):
        o = other if isinstance(other, Decimal) else Decimal(other, self.precision, self.scale)
        return Decimal(o._native / self._native)

    def __eq__(self, other):
        if isinstance(other, (int, float, str, Decimal, NativeDecimal128)):
            o = other if isinstance(other, Decimal) else Decimal(other, self.precision, self.scale)
            return self._native == o._native
        return False

    def __ne__(self, other):
        return not self.__eq__(other)

    def __lt__(self, other):
        o = other if isinstance(other, Decimal) else Decimal(other, self.precision, self.scale)
        return self._native < o._native

    def __le__(self, other):
        o = other if isinstance(other, Decimal) else Decimal(other, self.precision, self.scale)
        return self._native <= o._native

    def __gt__(self, other):
        o = other if isinstance(other, Decimal) else Decimal(other, self.precision, self.scale)
        return self._native > o._native

    def __ge__(self, other):
        o = other if isinstance(other, Decimal) else Decimal(other, self.precision, self.scale)
        return self._native >= o._native

    def __str__(self) -> str:
        return self.to_string()

    def __repr__(self) -> str:
        return f"Decimal('{self.to_string()}', precision={self.precision}, scale={self.scale})"

    def __float__(self) -> float:
        return self.to_double()

    def __int__(self) -> int:
        return int(self.to_double())

Decimal128 = Decimal


class DecimalAccessor:
    """
    Vectorized Fixed-Point Decimal accessor on OpenKL Series (`s.decimal`).
    """
    def __init__(self, series):
        self._series = series
        if not self._series._col.is_decimal():
            raise TypeError("Series is not of Decimal128 data type")

    @property
    def precision(self) -> int:
        return self._series._col.decimal_precision()

    @property
    def scale(self) -> int:
        return self._series._col.decimal_scale()

    def to_string(self):
        from .series import Series
        strs = _openkl.decimal_to_strings(self._series._col)
        return Series(strs, name=self._series.name, dtype="string")

    def to_float(self):
        from .series import Series
        vals = _openkl.decimal_to_doubles(self._series._col)
        return Series(vals, name=self._series.name, dtype="float64")

    def format_currency(self, symbol: str = "$", decimals: int = 2, grouping: bool = True):
        from .series import Series
        formatted = _openkl.decimal_format_currency(self._series._col, symbol, decimals, grouping)
        return Series(formatted, name=self._series.name, dtype="string")

    def round(self, decimals: int, mode: Union[str, RoundingMode] = "half_even"):
        from .series import Series
        m = _parse_rounding_mode(mode)
        col = _openkl.decimal_round(self._series._col, decimals, m)
        return Series(col, name=self._series.name)

    def rescale(self, new_scale: int, mode: Union[str, RoundingMode] = "half_even"):
        from .series import Series
        m = _parse_rounding_mode(mode)
        col = _openkl.decimal_rescale(self._series._col, new_scale, m)
        return Series(col, name=self._series.name)

    def sum(self) -> Decimal:
        native = _openkl.decimal_sum(self._series._col)
        return Decimal(native)

    def mean(self, target_scale: Optional[int] = None) -> Decimal:
        s = target_scale if target_scale is not None else self.scale
        native = _openkl.decimal_mean(self._series._col, s)
        return Decimal(native)

    def min(self) -> Decimal:
        native = _openkl.decimal_min(self._series._col)
        return Decimal(native)

    def max(self) -> Decimal:
        native = _openkl.decimal_max(self._series._col)
        return Decimal(native)


def from_strings(strings: List[str], precision: int = 38, scale: int = 2,
                 device: str = "cpu", name: str = ""):
    from .series import Series
    dev = _parse_device(device)
    col = _openkl.decimal_from_strings([str(s) for s in strings], precision, scale, dev, name)
    return Series(col, name=name)


def from_doubles(values: Union[List[float], np.ndarray], precision: int = 38, scale: int = 2,
                 device: str = "cpu", name: str = ""):
    from .series import Series
    dev = _parse_device(device)
    val_list = [float(v) for v in values]
    col = _openkl.decimal_from_doubles(val_list, precision, scale, dev, name)
    return Series(col, name=name)


def to_decimal(series, precision: int = 38, scale: int = 2):
    """
    Convert any numeric or string Series into a Decimal128 Series.
    """
    from .series import Series
    if not isinstance(series, Series):
        series = Series(series)
    if series._col.is_decimal():
        if series.decimal.scale == scale and series.decimal.precision == precision:
            return series
        return series.decimal.rescale(scale)

    # Convert from strings or floats
    str_list = [str(x) for x in series.tolist()]
    return from_strings(str_list, precision=precision, scale=scale, name=series.name)
