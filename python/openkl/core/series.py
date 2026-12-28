import numpy as np
try:
    from .. import _openkl
except ImportError:
    import _openkl

def _parse_device(dev_str):
    if isinstance(dev_str, _openkl.DeviceType):
        return dev_str
    if not isinstance(dev_str, str):
        return _openkl.DeviceType.Auto
    d = dev_str.lower()
    if d == "cpu":
        return _openkl.DeviceType.CPU
    elif d == "metal":
        return _openkl.DeviceType.Metal
    elif d == "cuda":
        return _openkl.DeviceType.CUDA
    elif d in ("hip", "rocm"):
        return _openkl.DeviceType.HIP
    return _openkl.DeviceType.Auto

class Series:
    """
    OpenKL hardware-accelerated 1D columnar Series.
    Designed for high-throughput analytics on Apple Silicon (Metal) and multi-core CPUs.
    """
    def __init__(self, data, name=None, dtype=None, device="auto", index=None, requires_grad=False):
        self._name = name or ""
        self._index = [str(x) for x in index] if index is not None else None
        self._list_col = None
        self._struct_col = None
        self.requires_grad = bool(requires_grad)
        self.grad = None
        self._grad_fn = None
        dev = _parse_device(device)

        if isinstance(data, dict):
            if index is None:
                self._index = [str(x) for x in data.keys()]
            data = list(data.values())

        if isinstance(data, _openkl.Column):
            self._col = data
            if name:
                self._col.set_name(str(name))
        elif isinstance(data, _openkl.ListColumn):
            self._list_col = data
            self._col = data.values
            self._size_override = len(data)
            if name:
                self._list_col.name = str(name)
        elif isinstance(data, _openkl.StructColumn):
            self._struct_col = data
            self._col = data.field(0) if data.num_fields > 0 else None
            self._size_override = len(data)
            if name:
                self._struct_col.name = str(name)
        elif hasattr(dtype, "dimension") or (isinstance(dtype, str) and dtype.lower().startswith("vector")) or (dtype is not None and getattr(_openkl, "DataType", None) is not None and dtype == getattr(_openkl.DataType, "Vector", None)):
            dim = getattr(dtype, "dimension", None)
            if isinstance(dtype, str) and "(" in dtype:
                try:
                    dim = int(dtype[dtype.find("(")+1:dtype.find(")")].strip())
                except Exception:
                    dim = None
            arr = np.asarray(data, dtype=np.float32)
            if arr.ndim != 2:
                raise ValueError(f"Vector data must be 2D array of shape (N, dim), got ndim={arr.ndim}")
            if dim is not None and arr.shape[1] != dim:
                raise ValueError(f"Vector dimension mismatch: expected {dim}, got {arr.shape[1]}")
            if not arr.flags['C_CONTIGUOUS']:
                arr = np.ascontiguousarray(arr)
            self._col = _openkl.Column.from_flat_vectors(arr, arr.shape[0], arr.shape[1], dev, str(self._name))
        elif dtype in ("category", "categorical") or hasattr(dtype, "categories"):
            str_list = [str(x) for x in data]
            fixed_cats = dtype.categories if hasattr(dtype, "categories") and dtype.categories is not None else []
            ord_flag = getattr(dtype, "ordered", False)
            self._col = _openkl.make_categorical(str_list, fixed_cats, ord_flag, dev, str(self._name))
        elif dtype in ("timestamp", "timestamp[ns]", "datetime", "datetime64"):
            from ..analytics.temporal import to_datetime
            ts_s = to_datetime(data)
            self._col = ts_s._col
            if name:
                self._col.set_name(str(name))
        elif dtype is not None and (str(dtype).lower().startswith("decimal") or dtype == _openkl.DataType.Decimal128):
            from .decimal import from_strings
            dt_s = str(dtype).lower()
            p, s = 38, 2
            if "(" in dt_s and ")" in dt_s:
                parts = dt_s[dt_s.find("(")+1:dt_s.find(")")].split(",")
                p = int(parts[0].strip())
                if len(parts) > 1:
                    s = int(parts[1].strip())
            str_data = [str(x) for x in data]
            dec_s = from_strings(str_data, precision=p, scale=s, device=dev, name=str(self._name))
            self._col = dec_s._col
        elif isinstance(data, (list, tuple)) and len(data) > 0 and hasattr(data[0], "precision") and hasattr(data[0], "scale"):
            from .decimal import from_strings
            p = data[0].precision
            s = data[0].scale
            str_data = [d.to_string() for d in data]
            dec_s = from_strings(str_data, precision=p, scale=s, device=dev, name=str(self._name))
            self._col = dec_s._col
        elif isinstance(data, (list, tuple)) and len(data) > 0 and all(isinstance(x, (str, bytes, bytearray)) for x in data):
            self._col = _openkl.Column.from_strings(list(data), dev, str(self._name))
        elif isinstance(data, np.ndarray) and data.dtype.kind in ('U', 'S', 'O'):
            if data.dtype.kind == 'S':
                self._col = _openkl.Column.from_strings([bytes(x) for x in data], dev, str(self._name))
            elif data.dtype.kind == 'O' and len(data) > 0 and isinstance(data[0], (bytes, bytearray)):
                self._col = _openkl.Column.from_strings([bytes(x) for x in data], dev, str(self._name))
            else:
                self._col = _openkl.Column.from_strings([str(x) for x in data], dev, str(self._name))
        elif isinstance(data, np.ndarray) and np.issubdtype(data.dtype, np.datetime64):
            arr_ns = np.ascontiguousarray(data.astype("datetime64[ns]").view("int64"))
            col_int = _openkl.Column.from_numpy(arr_ns, dev, str(self._name))
            self._col = _openkl.to_timestamp_column(col_int)
        else:
            if not isinstance(data, np.ndarray):
                if isinstance(data, (list, tuple)) and len(data) > 0 and isinstance(data[0], (list, tuple, np.ndarray)):
                    data = np.asarray(data, dtype=np.float32)
                else:
                    data = np.asarray(data)
                    if dtype in ("int64", np.int64):
                        data = data.astype(np.int64)
                    elif dtype in ("float64", np.float64):
                        data = data.astype(np.float64)
                    elif data.dtype == np.float64:
                        data = data.astype(np.float32)
                    elif data.dtype == np.int64:
                        if len(data) > 0 and (np.max(data) > 2147483647 or np.min(data) < -2147483648):
                            data = data.astype(np.int64)
                        else:
                            data = data.astype(np.int32)
            elif data.ndim == 2 and data.dtype != np.float32:
                data = data.astype(np.float32)

            if data.dtype.kind in ('U', 'S', 'O'):
                self._col = _openkl.Column.from_strings([str(x) for x in data], dev, str(self._name))
                return

            if not data.flags['C_CONTIGUOUS']:
                data = np.ascontiguousarray(data)

            self._col = _openkl.Column.from_numpy(data, dev, str(self._name))

    @property
    def str(self):
        """Vectorized string accessor for OpenKL Series."""
        return StringAccessor(self)

    @property
    def dt(self):
        """Vectorized temporal accessor for OpenKL Series."""
        from ..analytics.temporal import DatetimeProperties
        return DatetimeProperties(self)

    @property
    def vec(self):
        """Vectorized AI embedding accessor for OpenKL Series."""
        from ..ai.vector import VectorAccessor
        return VectorAccessor(self)

    @property
    def shape(self):
        return (len(self),)

    @property
    def ndim(self):
        return 1

    @property
    def size(self):
        return len(self)

    def backward(self, gradient=None):
        """Reverse-mode automatic differentiation over tabular Series."""
        from ..autograd import backward as _backward
        _backward(self, gradient)

    def multiply_scalar(self, val):
        return self * float(val)

    def add_scalar(self, val):
        return self + float(val)

    def __float__(self):
        if len(self) == 1:
            return float(self.to_numpy()[0])
        raise TypeError(f"Only length-1 Series can be converted to float, got len {len(self)}")

    def cosine_similarity(self, query, device="auto"):
        """Compute Cosine Similarity against a query vector."""
        return self.vec.cosine_similarity(query, device=device)

    def dot_product(self, query, device="auto"):
        """Compute Dot Product against a query vector."""
        return self.vec.dot_product(query, device=device)

    def l2_distance(self, query, device="auto"):
        """Compute Euclidean (L2) Distance against a query vector."""
        return self.vec.l2_distance(query, device=device)

    @property
    def geo(self):
        """Vectorized GeoSpatial accessor for coordinates and geohash."""
        from ..extensions.geo import GeoAccessor
        return GeoAccessor(self)

    @property
    def h3(self):
        """Vectorized Geospatial H3 / S2 Hierarchical Hexagonal Indexing accessor."""
        from ..extensions.h3 import H3Accessor
        return H3Accessor(self)

    @property
    def codec(self):
        """Hardware-Accelerated Dynamic Codec & Compressed Execution accessor."""
        from ..extensions.codec import CodecAccessor
        return CodecAccessor(self)

    @property
    def list(self):
        """Polars-parity nested List accessor (`s.list`)."""
        from .nested import ListAccessor
        return ListAccessor(self)

    @property
    def struct(self):
        """Polars-parity Struct accessor (`s.struct`)."""
        from .nested import StructAccessor
        if hasattr(self, "_struct_col") and self._struct_col is not None:
            return StructAccessor(self._struct_col)
        raise AttributeError("Series is not a Struct column")

    @property
    def cat(self):
        """Vectorized categorical accessor (`s.cat`)."""
        from .categorical import CategoricalAccessor
        return CategoricalAccessor(self)

    @property
    def decimal(self):
        """Vectorized fixed-point decimal and currency analytics accessor (`s.decimal`)."""
        from .decimal import DecimalAccessor
        return DecimalAccessor(self)

    def to_torch(self, device: str = "cpu"):
        """Zero-copy export into a PyTorch Tensor."""
        from ..ai.ml import to_torch
        return to_torch(self, device=device)

    def to_jax(self):
        """Zero-copy export into a JAX array."""
        from ..ai.ml import to_jax
        return to_jax(self)

    def to_dlpack(self, stream=None, max_version=None, dl_device=None, copy=None):
        """Zero-copy export to DLPack capsule."""
        from ..compute.ndarray import NDArray
        return NDArray.from_column(self._col).__dlpack__(stream=stream, max_version=max_version, dl_device=dl_device, copy=copy)

    def __dlpack__(self, stream=None, max_version=None, dl_device=None, copy=None):
        """Standard Python Array API DLPack export protocol."""
        return self.to_dlpack(stream=stream, max_version=max_version, dl_device=dl_device, copy=copy)

    def __dlpack_device__(self):
        """Standard Python Array API DLPack device inquiry protocol."""
        from ..compute.ndarray import NDArray
        return NDArray.from_column(self._col).__dlpack_device__()

    def __arrow_c_array__(self, requested_schema=None):
        """Standard Apache Arrow C Data Interface PyCapsule export protocol."""
        return _openkl.export_column_to_c_capsule(self._col)

    def to_arrow(self):
        """Export Series to PyArrow Array via zero-copy PyCapsules."""
        from .c_data import to_arrow
        return to_arrow(self)

    @classmethod
    def from_arrow(cls, arrow_array, device: str = "cpu") -> "Series":
        """Import Series from PyArrow Array or any object implementing __arrow_c_array__."""
        from .c_data import from_arrow
        res = from_arrow(arrow_array, device=device)
        if isinstance(res, Series):
            return res
        elif hasattr(res, "columns") and len(res.columns) == 1:
            return res[res.columns[0]]
        raise TypeError(f"Cannot convert {type(arrow_array)} to Series")

    @property
    def values(self):
        """
         OpenKL Column <-> NDArray Interop.
        Returns a zero-copy OpenKL NDArray view over this Series' underlying column memory.
        """
        from ..compute.ndarray import NDArray
        return NDArray.from_column(self._col)

    @property
    def name(self):
        return self._col.name()

    @name.setter
    def name(self, val):
        self._name = str(val)
        self._col.set_name(str(val))

    @property
    def dtype(self):
        t = self._col.type()
        if t == _openkl.DataType.Categorical:
            from .categorical import CategoricalDtype
            return CategoricalDtype(self._col.categories, self._col.is_ordered)
        if t == _openkl.DataType.Decimal128:
            return f"decimal128({self._col.decimal_precision()}, {self._col.decimal_scale()})"
        return t

    @property
    def device(self):
        return str(self._col.device()).replace("DeviceType.", "")

    def __len__(self):
        if hasattr(self, "_size_override") and self._size_override is not None:
            return self._size_override
        return self._col.size() if self._col is not None else 0

    # =========================================================================
    # Reductions & Statistics
    # =========================================================================

    def sum(self, device="auto"):
        """Calculate the sum of elements, accelerated via Metal or CPU SIMD."""
        if self._col.is_decimal():
            return self.decimal.sum()
        dev = _parse_device(device)
        s_val = _openkl.sum(self._col, dev)
        from ..autograd import is_grad_enabled, SumBackward
        if is_grad_enabled() and self.requires_grad:
            res = Series([s_val], dtype=np.float32, name=self.name, requires_grad=True)
            res._grad_fn = SumBackward(self, axes=None, keepdims=False)
            return res
        return s_val

    def mean(self, device="auto"):
        """Calculate the mean of elements."""
        if self._col.is_decimal():
            return self.decimal.mean()
        dev = _parse_device(device)
        m_val = _openkl.mean(self._col, dev)
        from ..autograd import is_grad_enabled, MeanBackward
        if is_grad_enabled() and self.requires_grad:
            res = Series([m_val], dtype=np.float32, name=self.name, requires_grad=True)
            res._grad_fn = MeanBackward(self, axes=None, keepdims=False)
            return res
        return m_val

    def min(self, device="auto"):
        """Calculate the minimum element, accelerated via Metal or CPU SIMD."""
        if self._col.is_decimal():
            return self.decimal.min()
        dev = _parse_device(device)
        return _openkl.min(self._col, dev)

    def max(self, device="auto"):
        """Calculate the maximum element, accelerated via Metal or CPU SIMD."""
        if self._col.is_decimal():
            return self.decimal.max()
        dev = _parse_device(device)
        return _openkl.max(self._col, dev)

    def var(self, ddof=1, device="auto"):
        """Calculate variance with degrees of freedom (default ddof=1)."""
        dev = _parse_device(device)
        return _openkl.var(self._col, int(ddof), dev)

    def std(self, ddof=1, device="auto"):
        """Calculate standard deviation with degrees of freedom (default ddof=1)."""
        dev = _parse_device(device)
        return _openkl.std(self._col, int(ddof), dev)

    # =========================================================================
    # Unary Math Functions
    # =========================================================================

    def abs(self, device="auto"):
        """Element-wise absolute value."""
        dev = _parse_device(device)
        return Series(_openkl.abs(self._col, dev), name=self.name)

    def sqrt(self, device="auto"):
        """Element-wise square root."""
        dev = _parse_device(device)
        return Series(_openkl.sqrt(self._col, dev), name=self.name)

    def exp(self, device="auto"):
        """Element-wise exponential e^x."""
        dev = _parse_device(device)
        return Series(_openkl.exp(self._col, dev), name=self.name)

    def log(self, device="auto"):
        """Element-wise natural logarithm ln(x)."""
        dev = _parse_device(device)
        return Series(_openkl.log(self._col, dev), name=self.name)

    # =========================================================================
    # Cumulative Operations
    # =========================================================================

    def cumsum(self, device="auto"):
        """Cumulative sum over elements."""
        return Series(_openkl.cum_sum(self._col), name=self.name, device=self.device)

    def cumprod(self):
        """Cumulative product over elements."""
        return Series(_openkl.cum_prod(self._col), name=self.name, device=self.device)

    def cummin(self):
        """Cumulative minimum over elements."""
        return Series(_openkl.cum_min(self._col), name=self.name, device=self.device)

    def cummax(self):
        """Cumulative maximum over elements."""
        return Series(_openkl.cum_max(self._col), name=self.name, device=self.device)

    # =========================================================================
    # Window & Analytical Functions
    # =========================================================================

    def shift(self, periods=1, fill_value=None):
        """Shift elements by desired number of periods with optional fill_value."""
        fill = float("nan") if fill_value is None else float(fill_value)
        return Series(_openkl.shift(self._col, int(periods), fill), name=self.name, device=self.device)

    def diff(self, periods=1):
        """First discrete difference of elements: x[i] - x[i - periods]."""
        return Series(_openkl.diff(self._col, int(periods)), name=self.name, device=self.device)

    def pct_change(self, periods=1):
        """Percentage change between current and a prior element: (x[i] - x[i-periods]) / x[i-periods]."""
        return Series(_openkl.pct_change(self._col, int(periods)), name=self.name, device=self.device)

    def rank(self, method="average", ascending=True):
        """Compute numerical data ranks with tie-breaking strategy."""
        method_map = {
            "average": _openkl.RankMethod.Average,
            "min": _openkl.RankMethod.Min,
            "max": _openkl.RankMethod.Max,
            "dense": _openkl.RankMethod.Dense,
            "first": _openkl.RankMethod.First
        }
        m = method_map.get(str(method).lower(), _openkl.RankMethod.Average)
        return Series(_openkl.rank(self._col, m, bool(ascending)), name=self.name, device=self.device)

    def rolling(self, window, min_periods=None, on=None):
        """Provide rolling window calculations over sliding observations or duration string (e.g. '30s')."""
        if isinstance(window, str):
            from ..analytics.resample import TimeRolling
            return TimeRolling(self, window=window, on=on, min_periods=min_periods)
        return Rolling(self, window, min_periods)

    def ewm(self, com=None, span=None, halflife=None, alpha=None, min_periods=0, adjust=True, ignore_na=False):
        """Provide exponentially weighted (EW) calculations."""
        return ExponentialMovingWindow(
            self,
            com=com,
            span=span,
            halflife=halflife,
            alpha=alpha,
            min_periods=min_periods,
            adjust=adjust,
            ignore_na=ignore_na
        )

    def quantile(self, q=0.5, interpolation="linear"):
        """Return value at the given quantile."""
        if isinstance(q, (list, tuple, np.ndarray)):
            res = [_openkl.column_quantile(self._col, float(qv), str(interpolation)) for qv in q]
            return Series(np.array(res, dtype=np.float64), name=self.name, device=self.device)
        return _openkl.column_quantile(self._col, float(q), str(interpolation))

    # =========================================================================
    # Arithmetic Operator Overloads (+, -, *, /, %, **)
    # =========================================================================

    def __add__(self, other):
        from ..autograd import is_grad_enabled, AddBackward
        is_grad = is_grad_enabled() and (self.requires_grad or getattr(other, "requires_grad", False))

        if isinstance(other, Series):
            if self._col.is_decimal() or other._col.is_decimal():
                from .decimal import to_decimal
                s1 = to_decimal(self)
                s2 = to_decimal(other)
                res_col = _openkl.decimal_add(s1._col, s2._col)
                res = Series(res_col, name=self.name)
            else:
                res_col = _openkl.add(self._col, other._col, _openkl.DeviceType.Auto)
                res = Series(res_col, name=self.name)
            if is_grad:
                res.requires_grad = True
                res._grad_fn = AddBackward(self, other)
            return res
        elif self._col.is_decimal():
            from .decimal import Decimal
            d = other if isinstance(other, Decimal) else Decimal(other, self.decimal.precision)
            res_col = _openkl.decimal_add_scalar(self._col, d._native)
            return Series(res_col, name=self.name)
        elif isinstance(other, (int, float, np.number)):
            res_col = _openkl.add_scalar(self._col, float(other), _openkl.DeviceType.Auto)
            res = Series(res_col, name=self.name)
            if is_grad:
                other_s = Series(np.full(len(self), float(other), dtype=np.float32), device=self.device)
                res.requires_grad = True
                res._grad_fn = AddBackward(self, other_s)
            return res
        return NotImplemented

    def __radd__(self, other):
        return self.__add__(other)

    def __sub__(self, other):
        from ..autograd import is_grad_enabled, SubBackward
        is_grad = is_grad_enabled() and (self.requires_grad or getattr(other, "requires_grad", False))

        if isinstance(other, Series):
            if self._col.is_decimal() or other._col.is_decimal():
                from .decimal import to_decimal
                s1 = to_decimal(self)
                s2 = to_decimal(other)
                res_col = _openkl.decimal_subtract(s1._col, s2._col)
                res = Series(res_col, name=self.name)
            else:
                res_col = _openkl.subtract(self._col, other._col, _openkl.DeviceType.Auto)
                res = Series(res_col, name=self.name)
            if is_grad:
                res.requires_grad = True
                res._grad_fn = SubBackward(self, other)
            return res
        elif self._col.is_decimal():
            from .decimal import Decimal
            d = other if isinstance(other, Decimal) else Decimal(other, self.decimal.precision)
            res_col = _openkl.decimal_subtract_scalar(self._col, d._native)
            return Series(res_col, name=self.name)
        elif isinstance(other, (int, float, np.number)):
            res_col = _openkl.subtract_scalar(self._col, float(other), _openkl.DeviceType.Auto)
            res = Series(res_col, name=self.name)
            if is_grad:
                other_s = Series(np.full(len(self), float(other), dtype=np.float32), device=self.device)
                res.requires_grad = True
                res._grad_fn = SubBackward(self, other_s)
            return res
        return NotImplemented

    def __rsub__(self, other):
        if self._col.is_decimal():
            from .decimal import Decimal
            d = other if isinstance(other, Decimal) else Decimal(other, self.decimal.precision)
            # scalar - series: negate (series - scalar)
            res_col = _openkl.decimal_subtract_scalar(self._col, d._native)
            # multiply by -1
            neg_one = Decimal("-1", self.decimal.precision, 0)
            res_col = _openkl.decimal_multiply_scalar(res_col, neg_one._native, res_col.decimal_scale(), _openkl.RoundingMode.HalfEven)
            return Series(res_col, name=self.name)
        elif isinstance(other, (int, float, np.number)):
            from ..autograd import is_grad_enabled
            if is_grad_enabled() and self.requires_grad:
                other_s = Series(np.full(len(self), float(other), dtype=self.to_numpy().dtype), device=self.device)
                return other_s.__sub__(self)
            res_col = _openkl.rsubtract_scalar(self._col, float(other), _openkl.DeviceType.Auto)
            return Series(res_col, name=self.name)
        return NotImplemented

    def __mul__(self, other):
        from ..autograd import is_grad_enabled, MulBackward
        is_grad = is_grad_enabled() and (self.requires_grad or getattr(other, "requires_grad", False))

        if isinstance(other, Series):
            if self._col.is_decimal() or other._col.is_decimal():
                from .decimal import to_decimal
                s1 = to_decimal(self)
                s2 = to_decimal(other)
                res_col = _openkl.decimal_multiply(s1._col, s2._col, -1, _openkl.RoundingMode.HalfEven)
                res = Series(res_col, name=self.name)
            else:
                res_col = _openkl.multiply(self._col, other._col, _openkl.DeviceType.Auto)
                res = Series(res_col, name=self.name)
            if is_grad:
                res.requires_grad = True
                res._grad_fn = MulBackward(self, other)
            return res
        elif self._col.is_decimal():
            from .decimal import Decimal
            d = other if isinstance(other, Decimal) else Decimal(other, self.decimal.precision)
            res_col = _openkl.decimal_multiply_scalar(self._col, d._native, -1, _openkl.RoundingMode.HalfEven)
            return Series(res_col, name=self.name)
        elif isinstance(other, (int, float, np.number)):
            res_col = _openkl.multiply_scalar(self._col, float(other), _openkl.DeviceType.Auto)
            res = Series(res_col, name=self.name)
            if is_grad:
                other_s = Series(np.full(len(self), float(other), dtype=np.float32), device=self.device)
                res.requires_grad = True
                res._grad_fn = MulBackward(self, other_s)
            return res
        return NotImplemented

    def __rmul__(self, other):
        return self.__mul__(other)

    def __truediv__(self, other):
        from ..autograd import is_grad_enabled, DivBackward
        is_grad = is_grad_enabled() and (self.requires_grad or getattr(other, "requires_grad", False))

        if isinstance(other, Series):
            if self._col.is_decimal() or other._col.is_decimal():
                from .decimal import to_decimal
                s1 = to_decimal(self)
                s2 = to_decimal(other)
                res_col = _openkl.decimal_divide(s1._col, s2._col, -1, _openkl.RoundingMode.HalfEven)
                res = Series(res_col, name=self.name)
            else:
                res_col = _openkl.divide(self._col, other._col, _openkl.DeviceType.Auto)
                res = Series(res_col, name=self.name)
            if is_grad:
                res.requires_grad = True
                res._grad_fn = DivBackward(self, other)
            return res
        elif self._col.is_decimal():
            from .decimal import Decimal
            d = other if isinstance(other, Decimal) else Decimal(other, self.decimal.precision)
            res_col = _openkl.decimal_divide_scalar(self._col, d._native, -1, _openkl.RoundingMode.HalfEven)
            return Series(res_col, name=self.name)
        elif isinstance(other, (int, float, np.number)):
            res_col = _openkl.divide_scalar(self._col, float(other), _openkl.DeviceType.Auto)
            res = Series(res_col, name=self.name)
            if is_grad:
                other_s = Series(np.full(len(self), float(other), dtype=np.float32), device=self.device)
                res.requires_grad = True
                res._grad_fn = DivBackward(self, other_s)
            return res
        return NotImplemented

    def __rtruediv__(self, other):
        if self._col.is_decimal():
            from .decimal import from_strings
            other_s = from_strings([str(other)] * len(self), precision=self.decimal.precision, scale=self.decimal.scale, device=self.device)
            return other_s.__truediv__(self)
        elif isinstance(other, (int, float, np.number)):
            res_col = _openkl.rdivide_scalar(self._col, float(other), _openkl.DeviceType.Auto)
            return Series(res_col, name=self.name)
        return NotImplemented

    def __mod__(self, other):
        if isinstance(other, Series):
            res_col = _openkl.modulo(self._col, other._col, _openkl.DeviceType.Auto)
            return Series(res_col, name=self.name)
        elif isinstance(other, (int, float, np.number)):
            if (self._col.type() == _openkl.DataType.Int64 and isinstance(other, (int, np.integer))
                    and abs(int(other)) > 2**53):
                return self % Series(np.full(len(self), int(other), dtype=np.int64), device=self.device)
            res_col = _openkl.modulo_scalar(self._col, float(other), _openkl.DeviceType.Auto)
            return Series(res_col, name=self.name)
        return NotImplemented

    def __rmod__(self, other):
        if isinstance(other, (int, float, np.number)):
            dtype = self.to_numpy().dtype
            if dtype.kind in "iu" and isinstance(other, (float, np.floating)):
                if not float(other).is_integer():
                    raise ValueError("Integer modulo requires an integral dividend")
                other = int(other)
            other_s = Series(np.full(len(self), other, dtype=dtype), device=self.device)
            return other_s.__mod__(self)
        return NotImplemented

    def __pow__(self, other):
        if isinstance(other, Series):
            res_col = _openkl.power(self._col, other._col, _openkl.DeviceType.Auto)
            return Series(res_col, name=self.name)
        elif isinstance(other, (int, float, np.number)):
            exp_val = float(other)
            res_col = _openkl.power_scalar(self._col, exp_val, _openkl.DeviceType.Auto)
            res = Series(res_col, name=self.name)
            from ..autograd import is_grad_enabled
            if is_grad_enabled() and self.requires_grad:
                res.requires_grad = True
                class PowBackward:
                    def __init__(self, x_in, p):
                        self.inputs = [x_in]
                        self.p = p
                    def backward(self, grad):
                        x = self.inputs[0]
                        if not getattr(x, "requires_grad", False):
                            return None
                        deriv = (x ** (self.p - 1.0)) * self.p
                        return grad * deriv
                res._grad_fn = PowBackward(self, exp_val)
            return res
        return NotImplemented

    def __rpow__(self, other):
        if isinstance(other, (int, float, np.number)):
            res_col = _openkl.rpower_scalar(self._col, float(other), _openkl.DeviceType.Auto)
            return Series(res_col, name=self.name)
        return NotImplemented

    def __neg__(self):
        res_col = _openkl.multiply_scalar(self._col, -1.0, _openkl.DeviceType.Auto)
        return Series(res_col, name=self.name)

    def __pos__(self):
        return self

    # =========================================================================
    # Comparison Operators (>, >=, <, <=, ==, !=)
    # =========================================================================

    def _compare_large_integer(self, other, operation):
        """Keep integer thresholds beyond float64's exact range out of double APIs."""
        if not isinstance(other, (int, np.integer)) or abs(int(other)) <= 2**53:
            return None
        integer_types = (_openkl.DataType.Int32, _openkl.DataType.Int64,
                         _openkl.DataType.UInt8, _openkl.DataType.Bool)
        if self._col.type() not in integer_types:
            return None
        from ..device_context import require_cpu
        require_cpu("Series exact integer comparison")
        value = int(other)
        if self._col.type() == _openkl.DataType.Int64 and -(2**63) <= value < 2**63:
            # This uncommon path trades a constant operand buffer for exactness.
            rhs = Series(np.full(len(self), value, dtype=np.int64), device="cpu")
            function = {"gt": _openkl.greater_than, "ge": _openkl.greater_equal,
                        "lt": _openkl.less_than, "le": _openkl.less_equal,
                        "eq": _openkl.equal, "ne": _openkl.not_equal}[operation]
            return Series(function(self._col, rhs._col, _openkl.DeviceType.CPU), name=f"{self.name}_{operation}")
        import operator
        constant = getattr(operator, operation)(0, value)
        result = Series(np.full(len(self), constant, dtype=np.uint8), name=f"{self.name}_{operation}", device="cpu")
        result._col = _openkl.set_null_mask(result._col, self.is_null()._col)
        return result

    def __gt__(self, other):
        exact = self._compare_large_integer(other, "gt")
        if exact is not None:
            return exact
        if isinstance(other, Series):
            if self._col.is_decimal() or other._col.is_decimal():
                from .decimal import to_decimal
                s1 = to_decimal(self)
                s2 = to_decimal(other)
                res = _openkl.decimal_greater_than(s1._col, s2._col)
                return Series(res, name=f"{self.name}_gt")
            res = _openkl.greater_than(self._col, other._col, _openkl.DeviceType.Auto)
            return Series(res, name=f"{self.name}_gt")
        elif self._col.is_decimal():
            from .decimal import from_strings, Decimal
            d = other if isinstance(other, Decimal) else Decimal(other, self.decimal.precision, self.decimal.scale)
            s2 = from_strings([d.to_string()] * len(self), self.decimal.precision, self.decimal.scale, self.device)
            res = _openkl.decimal_greater_than(self._col, s2._col)
            return Series(res, name=f"{self.name}_gt")
        elif isinstance(other, (int, float, np.number)):
            res = _openkl.greater_than(self._col, float(other), _openkl.DeviceType.Auto)
            return Series(res, name=f"{self.name}_gt")
        return NotImplemented

    def __ge__(self, other):
        exact = self._compare_large_integer(other, "ge")
        if exact is not None:
            return exact
        if isinstance(other, Series):
            if self._col.is_decimal() or other._col.is_decimal():
                from .decimal import to_decimal
                s1 = to_decimal(self)
                s2 = to_decimal(other)
                res = _openkl.decimal_greater_equal(s1._col, s2._col)
                return Series(res, name=f"{self.name}_ge")
            res = _openkl.greater_equal(self._col, other._col, _openkl.DeviceType.Auto)
            return Series(res, name=f"{self.name}_ge")
        elif self._col.is_decimal():
            from .decimal import from_strings, Decimal
            d = other if isinstance(other, Decimal) else Decimal(other, self.decimal.precision, self.decimal.scale)
            s2 = from_strings([d.to_string()] * len(self), self.decimal.precision, self.decimal.scale, self.device)
            res = _openkl.decimal_greater_equal(self._col, s2._col)
            return Series(res, name=f"{self.name}_ge")
        elif isinstance(other, (int, float, np.number)):
            res = _openkl.greater_equal(self._col, float(other), _openkl.DeviceType.Auto)
            return Series(res, name=f"{self.name}_ge")
        return NotImplemented

    def __lt__(self, other):
        exact = self._compare_large_integer(other, "lt")
        if exact is not None:
            return exact
        if isinstance(other, Series):
            if self._col.is_decimal() or other._col.is_decimal():
                from .decimal import to_decimal
                s1 = to_decimal(self)
                s2 = to_decimal(other)
                res = _openkl.decimal_less_than(s1._col, s2._col)
                return Series(res, name=f"{self.name}_lt")
            res = _openkl.less_than(self._col, other._col, _openkl.DeviceType.Auto)
            return Series(res, name=f"{self.name}_lt")
        elif self._col.is_decimal():
            from .decimal import from_strings, Decimal
            d = other if isinstance(other, Decimal) else Decimal(other, self.decimal.precision, self.decimal.scale)
            s2 = from_strings([d.to_string()] * len(self), self.decimal.precision, self.decimal.scale, self.device)
            res = _openkl.decimal_less_than(self._col, s2._col)
            return Series(res, name=f"{self.name}_lt")
        elif isinstance(other, (int, float, np.number)):
            res = _openkl.less_than(self._col, float(other), _openkl.DeviceType.Auto)
            return Series(res, name=f"{self.name}_lt")
        return NotImplemented

    def __le__(self, other):
        exact = self._compare_large_integer(other, "le")
        if exact is not None:
            return exact
        if isinstance(other, Series):
            if self._col.is_decimal() or other._col.is_decimal():
                from .decimal import to_decimal
                s1 = to_decimal(self)
                s2 = to_decimal(other)
                res = _openkl.decimal_less_equal(s1._col, s2._col)
                return Series(res, name=f"{self.name}_le")
            res = _openkl.less_equal(self._col, other._col, _openkl.DeviceType.Auto)
            return Series(res, name=f"{self.name}_le")
        elif self._col.is_decimal():
            from .decimal import from_strings, Decimal
            d = other if isinstance(other, Decimal) else Decimal(other, self.decimal.precision, self.decimal.scale)
            s2 = from_strings([d.to_string()] * len(self), self.decimal.precision, self.decimal.scale, self.device)
            res = _openkl.decimal_less_equal(self._col, s2._col)
            return Series(res, name=f"{self.name}_le")
        elif isinstance(other, (int, float, np.number)):
            res = _openkl.less_equal(self._col, float(other), _openkl.DeviceType.Auto)
            return Series(res, name=f"{self.name}_le")
        return NotImplemented

    def __eq__(self, other):
        exact = self._compare_large_integer(other, "eq")
        if exact is not None:
            return exact
        if isinstance(other, Series):
            if self._col.is_decimal() or other._col.is_decimal():
                from .decimal import to_decimal
                s1 = to_decimal(self)
                s2 = to_decimal(other)
                res = _openkl.decimal_equal(s1._col, s2._col)
                return Series(res, name=f"{self.name}_eq")
            if self._col.type() in (_openkl.DataType.String, _openkl.DataType.Categorical) or other._col.type() in (_openkl.DataType.String, _openkl.DataType.Categorical):
                if self._col.type() == other._col.type():
                    res = _openkl.equal(self._col, other._col, _openkl.DeviceType.Auto)
                    return Series(res, name=f"{self.name}_eq")
                mask = np.array([self._col.get_string(i) == other._col.get_string(i) for i in range(len(self))], dtype=bool)
                return Series(mask, name=f"{self.name}_eq", device=self.device)
            res = _openkl.equal(self._col, other._col, _openkl.DeviceType.Auto)
            return Series(res, name=f"{self.name}_eq")
        elif self._col.is_decimal():
            from .decimal import from_strings, Decimal
            d = other if isinstance(other, Decimal) else Decimal(other, self.decimal.precision, self.decimal.scale)
            s2 = from_strings([d.to_string()] * len(self), self.decimal.precision, self.decimal.scale, self.device)
            res = _openkl.decimal_equal(self._col, s2._col)
            return Series(res, name=f"{self.name}_eq")
        elif isinstance(other, (int, float, np.number)):
            res = _openkl.equal(self._col, float(other), _openkl.DeviceType.Auto)
            return Series(res, name=f"{self.name}_eq")
        elif isinstance(other, str):
            res = _openkl.equal(self._col, other, _openkl.DeviceType.Auto)
            return Series(res, name=f"{self.name}_eq")
        return NotImplemented

    def __ne__(self, other):
        exact = self._compare_large_integer(other, "ne")
        if exact is not None:
            return exact
        if isinstance(other, Series):
            if self._col.is_decimal() or other._col.is_decimal():
                from .decimal import to_decimal
                s1 = to_decimal(self)
                s2 = to_decimal(other)
                res = _openkl.decimal_not_equal(s1._col, s2._col)
                return Series(res, name=f"{self.name}_ne")
            if self._col.type() in (_openkl.DataType.String, _openkl.DataType.Categorical) or other._col.type() in (_openkl.DataType.String, _openkl.DataType.Categorical):
                if self._col.type() == other._col.type():
                    res = _openkl.not_equal(self._col, other._col, _openkl.DeviceType.Auto)
                    return Series(res, name=f"{self.name}_ne")
                mask = np.array([self._col.get_string(i) != other._col.get_string(i) for i in range(len(self))], dtype=bool)
                return Series(mask, name=f"{self.name}_ne", device=self.device)
            res = _openkl.not_equal(self._col, other._col, _openkl.DeviceType.Auto)
            return Series(res, name=f"{self.name}_ne")
        elif self._col.is_decimal():
            from .decimal import from_strings, Decimal
            d = other if isinstance(other, Decimal) else Decimal(other, self.decimal.precision, self.decimal.scale)
            s2 = from_strings([d.to_string()] * len(self), self.decimal.precision, self.decimal.scale, self.device)
            res = _openkl.decimal_not_equal(self._col, s2._col)
            return Series(res, name=f"{self.name}_ne")
        elif isinstance(other, (int, float, np.number)):
            res = _openkl.not_equal(self._col, float(other), _openkl.DeviceType.Auto)
            return Series(res, name=f"{self.name}_ne")
        elif isinstance(other, str):
            res = _openkl.not_equal(self._col, other, _openkl.DeviceType.Auto)
            return Series(res, name=f"{self.name}_ne")
        return NotImplemented

    # =========================================================================
    # Compound Boolean & Bitwise Operators (&, |, ^, ~)
    # =========================================================================

    def __and__(self, other):
        if isinstance(other, Series):
            res = _openkl.bitwise_and(self._col, other._col, _openkl.DeviceType.Auto)
            return Series(res, name=f"({self.name} & {other.name})")
        return NotImplemented

    def __or__(self, other):
        if isinstance(other, Series):
            res = _openkl.bitwise_or(self._col, other._col, _openkl.DeviceType.Auto)
            return Series(res, name=f"({self.name} | {other.name})")
        return NotImplemented

    def __xor__(self, other):
        if isinstance(other, Series):
            res = _openkl.bitwise_xor(self._col, other._col, _openkl.DeviceType.Auto)
            return Series(res, name=f"({self.name} ^ {other.name})")
        return NotImplemented

    def __invert__(self):
        res = _openkl.bitwise_not(self._col, _openkl.DeviceType.Auto)
        return Series(res, name=f"(~{self.name})")

    # =========================================================================
    # Filtering & Indexing
    # =========================================================================

    def filter(self, mask):
        """Filter rows according to a boolean mask Series."""
        if isinstance(mask, Series):
            filtered = _openkl.filter(self._col, mask._col)
            return Series(filtered, name=self.name)
        raise TypeError("mask must be an OpenKL Series")

    def __getitem__(self, key):
        if isinstance(key, Series):
            return self.filter(key)
        elif isinstance(key, (int, np.integer)):
            idx = int(key)
            if idx < 0:
                idx += len(self)
            if idx < 0 or idx >= len(self):
                raise IndexError(f"Index {key} out of bounds for Series with length {len(self)}")
            if self.is_null().to_numpy()[idx]:
                return None
            return self.to_numpy()[idx]
        elif isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            return self.take(np.arange(start, stop, step, dtype=np.int64).astype(np.uint64))
        elif isinstance(key, str):
            if self._index and key in self._index:
                idx = self._index.index(key)
                return self.to_numpy()[idx]
            raise KeyError(f"Label '{key}' not found in Series index")
        raise NotImplementedError(f"Indexing with type {type(key)} not supported")

    @property
    def iloc(self):
        """Pure integer-location based indexing for Series (.iloc)."""
        from .indexing import _ILocIndexer
        return _ILocIndexer(self)

    @property
    def loc(self):
        """Label and boolean-mask based indexing for Series (.loc)."""
        from .indexing import _LocIndexer
        return _LocIndexer(self)

    # =========================================================================
    # Data Cleaning & Conversion (Pandas API Parity)
    # =========================================================================

    def ffill(self, limit=None, inplace=False):
        """Hardware-accelerated forward fill of missing/NaN values."""
        lim = -1 if limit is None else int(limit)
        res = Series(_openkl.resample_ffill(self._col, lim), name=self.name, device=self.device)
        if inplace:
            self._col = res._col
            return None
        return res

    def bfill(self, limit=None, inplace=False):
        """Hardware-accelerated backward fill of missing/NaN values."""
        lim = -1 if limit is None else int(limit)
        res = Series(_openkl.resample_bfill(self._col, lim), name=self.name, device=self.device)
        if inplace:
            self._col = res._col
            return None
        return res

    def interpolate(self, method="linear", inplace=False):
        """Hardware-accelerated linear interpolation across missing/NaN values."""
        res = Series(_openkl.resample_interpolate(self._col, str(method)), name=self.name, device=self.device)
        if inplace:
            self._col = res._col
            return None
        return res

    def fillna(self, value=None, method=None, inplace=False):
        """Fill NA/NaN values using specified value or propagation method ('ffill', 'bfill')."""
        if method == "ffill":
            return self.ffill(inplace=inplace)
        elif method == "bfill":
            return self.bfill(inplace=inplace)

        arr = self.to_numpy().copy()
        if np.issubdtype(arr.dtype, np.floating):
            nan_mask = np.isnan(arr)
        else:
            nan_mask = np.isin(arr, [None, np.nan])
        if value is not None:
            arr[nan_mask] = value
        res = Series(arr, name=self.name, device=self.device)
        if inplace:
            self._col = res._col
            return None
        return res

    def isna(self):
        """Detect missing values (NaN or None)."""
        arr = self.to_numpy()
        if np.issubdtype(arr.dtype, np.floating):
            mask = np.isnan(arr)
        else:
            mask = np.isin(arr, [None, np.nan])
        return Series(mask.astype(bool), name=f"{self.name}_isna", device=self.device)

    def isnull(self):
        """Alias for isna."""
        return self.isna()

    def notna(self):
        """Detect non-missing values."""
        return ~self.isna()

    def notnull(self):
        """Alias for notna."""
        return self.notna()

    def dropna(self, inplace=False):
        """Return Series with missing values removed."""
        mask = self.notna()
        res = self.filter(mask)
        if inplace:
            self._col = res._col
            return None
        return res

    def replace(self, to_replace, value=None, inplace=False):
        """Replace values given in to_replace with value."""
        arr = self.to_numpy().copy()
        if isinstance(to_replace, dict):
            for old_v, new_v in to_replace.items():
                try:
                    mask = (arr == old_v)
                    if np.any(mask):
                        if arr.dtype.kind in ('i', 'u', 'f') and isinstance(new_v, str):
                            arr = arr.astype(object)
                        arr[mask] = new_v
                except Exception:
                    pass
        else:
            try:
                mask = (arr == to_replace)
                if np.any(mask):
                    if arr.dtype.kind in ('i', 'u', 'f') and isinstance(value, str):
                        arr = arr.astype(object)
                    arr[mask] = value
            except Exception:
                pass
        res = Series(arr, name=self.name, device=self.device)
        if inplace:
            self._col = res._col
            return None
        return res

    def astype(self, dtype):
        """Cast Series to specified data type."""
        target = str(dtype).lower()
        arr = self.to_numpy()
        if "int32" in target or target in ("int", "int_"):
            return Series(arr.astype(np.int32), name=self.name, device=self.device)
        elif "int64" in target:
            return Series(arr.astype(np.int64), name=self.name, device=self.device)
        elif "float32" in target or target in ("float", "float_"):
            return Series(arr.astype(np.float32), name=self.name, device=self.device)
        elif "float64" in target or "double" in target:
            return Series(arr.astype(np.float64), name=self.name, device=self.device)
        elif target in ("str", "string"):
            return Series([str(x) for x in arr], name=self.name, device=self.device)
        elif target in ("bool", "boolean"):
            return Series(arr.astype(bool), name=self.name, device=self.device)
        elif target in ("category", "categorical") or hasattr(dtype, "categories"):
            from .categorical import Categorical
            return Categorical(list(arr), dtype=dtype, name=self.name, device=self.device)
        elif target in ("timestamp", "datetime", "datetime64"):
            from ..analytics.temporal import to_datetime
            return to_datetime(self)
        raise ValueError(f"Unsupported astype target: {dtype}")

    def copy(self, deep=True):
        """Return a copy of the Series."""
        return Series(self.to_numpy().copy(), name=self.name, device=self.device)

    def reset_index(self, drop=True):
        """Reset the index of the Series."""
        return self.copy()

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(f"'Series' object has no attribute '{name}'")
        from ..analytics.pandas_compat import is_pandas_compat_enabled, execute_pandas_fallback
        if is_pandas_compat_enabled():
            return lambda *args, **kwargs: execute_pandas_fallback(self, name, *args, **kwargs)
        raise AttributeError(f"'Series' object has no attribute '{name}'")


    # =========================================================================
    # Relational & Sorting Operations
    # =========================================================================

    def argsort(self, ascending=True):
        """Return the indices that would sort this Series."""
        return np.array(_openkl.argsort(self._col, bool(ascending)), dtype=np.uint64)

    def sort_values(self, ascending=True):
        """Sort Series by values."""
        sorted_col = _openkl.sort(self._col, bool(ascending))
        return Series(sorted_col, name=self.name, device=self.device)

    def take(self, indices):
        """Gather values at specified index positions."""
        idx_arr = np.ascontiguousarray(indices, dtype=np.uint64)
        gathered = _openkl.take(self._col, idx_arr)
        return Series(gathered, name=self.name, device=self.device)

    # =========================================================================
    # JIT UDF Compilation & Transforms
    # =========================================================================

    def apply(self, func_or_expr, engine="auto", out_dtype="float64", fastmath=True, parallel=True):
        """Apply a custom scalar function or MSL expression with hardware JIT acceleration.

        Parameters
        ----------
        func_or_expr : callable or str
            Python function/lambda or Metal Shading Language (MSL) expression.
        engine : str, default 'auto'
            'auto' (attempts Metal GPU, falls back to Numba CPU JIT, then C++),
            'metal' (Apple Metal GPU JIT runtime shader compiler),
            'numba' (Numba/LLVM multi-core parallel JIT),
            'cpu' (vectorized CPU fallback).
        out_dtype : str, default 'float64'
            Result dtype ('float64' or 'float32').
        """
        from ..compute.jit import apply_series_udf
        return apply_series_udf(self, func_or_expr, engine=engine, out_dtype=out_dtype, fastmath=fastmath, parallel=parallel)

    def map(self, func_or_expr, engine="auto", out_dtype="float64"):
        """Map values using a custom function or MSL expression."""
        return self.apply(func_or_expr, engine=engine, out_dtype=out_dtype)

    def multi_gpu_sum(self, num_devices: int = 0) -> float:
        """Perform multi-stream parallel reduction across available hardware devices."""
        from ..compute.multi_gpu import multi_gpu_sum
        return multi_gpu_sum(self, num_devices=num_devices)

    def multi_gpu_add(self, other, num_devices: int = 0):
        """Perform multi-stream parallel addition across available hardware devices."""
        from ..compute.multi_gpu import multi_gpu_add
        return multi_gpu_add(self, other, num_devices=num_devices)

    # =========================================================================
    # Conversion & Representation
    # =========================================================================

    @property
    def data_ptr(self) -> int:
        """Raw memory address of the backing column buffer."""
        return self._col.data_ptr()

    def to_tensor_view(self):
        """Convert Series to 1D NDArray tensor view with zero copy."""
        from ..ndarray import NDArray
        handle = self._col.to_tensor_view()
        return NDArray(handle)

    to_tensor = to_tensor_view

    def to_numpy(self):
        """Return as a NumPy array."""
        if hasattr(self, "_list_col") and self._list_col is not None:
            return np.array(self.to_list(), dtype=object)
        return self._col.to_numpy()

    def to_list(self):
        """Return as a standard Python list."""
        if hasattr(self, "_list_col") and self._list_col is not None:
            return [self._list_col.get_as_strings(i) for i in range(len(self._list_col))]
        return self._col.to_list()

    tolist = to_list

    def to_pandas(self):
        """Zero-copy convert OpenKL Series to Pandas Series."""
        from .interop import to_pandas
        return to_pandas(self)

    def to_polars(self):
        """Zero-copy convert OpenKL Series to Polars Series."""
        from .interop import to_polars
        return to_polars(self)

    def is_null(self):
        """Return boolean mask Series indicating null values."""
        from .nulls import is_null
        return is_null(self)

    isna = is_null
    isnull = is_null

    def is_not_null(self):
        """Return boolean mask Series indicating valid (non-null) values."""
        from .nulls import is_not_null
        return is_not_null(self)

    notna = is_not_null
    notnull = is_not_null

    def null_count(self):
        """Return the count of null values in this Series."""
        from .nulls import null_count
        return null_count(self)

    def fill_null(self, value=None, strategy=None, method=None):
        """Fill null values with a scalar or strategy."""
        from .nulls import fill_null
        return fill_null(self, value=value, strategy=strategy, method=method)

    fillna = fill_null

    def drop_nulls(self):
        """Drop null values from this Series."""
        from .nulls import drop_nulls
        return drop_nulls(self)

    dropna = drop_nulls

    def __repr__(self):
        if hasattr(self, "_list_col") and self._list_col is not None:
            return repr(self._list_col)
        return self._col.to_string(10)

    def _repr_html_(self):
        """Render a clean HTML representation for Series in Jupyter Notebooks."""
        n = len(self)
        if n == 0:
            return f"<em>Empty Series (Name: {self.name}, dtype: {self.dtype})</em>"
        show = min(n, 10)
        arr = self.to_numpy()
        rows = "".join(f"<tr><th>{i}</th><td>{arr[i]}</td></tr>" for i in range(show))
        info = f"<p>Length: {n}, dtype: {self.dtype}, Name: {self.name}</p>"
        return f"<table border='1' class='dataframe'><thead><tr><th></th><th>{self.name}</th></tr></thead><tbody>{rows}</tbody></table>{info}"

class StringAccessor:
    """Vectorized string methods for OpenKL Series (Pandas & Polars parity)."""
    def __init__(self, series):
        self._s = series

    def len(self):
        """Compute the length of each string."""
        return Series(_openkl.str_len(self._s._col), name=f"{self._s.name}_len", device=self._s.device)

    def lengths(self):
        """Alias for len() matching Polars API."""
        return self.len()

    def contains(self, pat, regex=False):
        """Check whether each string contains pattern (substring or regex)."""
        return Series(_openkl.str_contains(self._s._col, str(pat), bool(regex)), name=f"{self._s.name}_contains", device=self._s.device)

    def startswith(self, prefix):
        """Check whether each string starts with prefix."""
        return Series(_openkl.str_startswith(self._s._col, str(prefix)), name=f"{self._s.name}_startswith", device=self._s.device)

    def starts_with(self, prefix):
        """Polars alias for startswith."""
        return self.startswith(prefix)

    def endswith(self, suffix):
        """Check whether each string ends with suffix."""
        return Series(_openkl.str_endswith(self._s._col, str(suffix)), name=f"{self._s.name}_endswith", device=self._s.device)

    def ends_with(self, suffix):
        """Polars alias for endswith."""
        return self.endswith(suffix)

    def lower(self):
        """Convert each string to lowercase."""
        return Series(_openkl.str_lower(self._s._col), name=self._s.name, device=self._s.device)

    def to_lowercase(self):
        """Polars alias for lower()."""
        return self.lower()

    def upper(self):
        """Convert each string to uppercase."""
        return Series(_openkl.str_upper(self._s._col), name=self._s.name, device=self._s.device)

    def to_uppercase(self):
        """Polars alias for upper()."""
        return self.upper()

    def replace(self, from_str, to_str):
        """Replace occurrences of substring with target string."""
        return Series(_openkl.str_replace(self._s._col, str(from_str), str(to_str)), name=self._s.name, device=self._s.device)

    def replace_all(self, pattern, replacement):
        """Replace all regular expression matches with replacement string."""
        import re
        cleaned_pat = re.sub(r"\(\?P<[a-zA-Z_][a-zA-Z0-9_]*>", "(", str(pattern))
        return Series(_openkl.str_replace_all_regex(self._s._col, cleaned_pat, str(replacement)), name=self._s.name, device=self._s.device)

    def extract(self, pat, group_index=1, expand=False):
        """
        Extract regular expression capture groups.
        If expand=True, returns a DataFrame with extracted capture group columns.
        If expand=False, returns a Series for the specified group_index.
        """
        import re
        cleaned_pat = re.sub(r"\(\?P<[a-zA-Z_][a-zA-Z0-9_]*>", "(", str(pat))
        if expand:
            from .dataframe import DataFrame
            try:
                rx = re.compile(pat)
                if rx.groupindex:
                    group_names = list(rx.groupindex.keys())
                elif rx.groups > 1:
                    group_names = [str(i) for i in range(rx.groups)]
                else:
                    group_names = [self._s.name or "0"]
            except Exception:
                group_names = [self._s.name or "0"]

            tbl = _openkl.str_extract_groups(self._s._col, cleaned_pat, group_names)
            return DataFrame(tbl)
        else:
            return Series(_openkl.str_extract(self._s._col, cleaned_pat, int(group_index)), name=self._s.name, device=self._s.device)

    def extract_all(self, pat):
        """Extract all regex matches into a ListColumn Series."""
        import re
        cleaned_pat = re.sub(r"\(\?P<[a-zA-Z_][a-zA-Z0-9_]*>", "(", str(pat))
        return Series(_openkl.str_extract_all(self._s._col, cleaned_pat), name=f"{self._s.name}_extracted", device=self._s.device)

    def split(self, by=" ", expand=False, n=-1):
        """
        Split strings by delimiter.
        If expand=True, returns a DataFrame of split columns.
        If expand=False, returns a Series of lists.
        """
        if expand:
            from .dataframe import DataFrame
            tbl = _openkl.str_split_expand(self._s._col, str(by), int(n))
            return DataFrame(tbl)
        else:
            return Series(_openkl.str_split(self._s._col, str(by)), name=f"{self._s.name}_split", device=self._s.device)

    def slice(self, offset, length=None):
        """Substring slice supporting positive and negative offsets."""
        length_val = 999999999 if length is None else int(length)
        return Series(_openkl.str_slice(self._s._col, int(offset), length_val), name=self._s.name, device=self._s.device)

    def strip(self, chars=" \t\r\n"):
        """Strip leading and trailing characters."""
        return Series(_openkl.str_strip(self._s._col, str(chars)), name=self._s.name, device=self._s.device)

    def strip_chars(self, chars=" \t\r\n"):
        """Polars alias for strip()."""
        return self.strip(chars)

    def lstrip(self, chars=" \t\r\n"):
        """Strip leading characters."""
        return Series(_openkl.str_lstrip(self._s._col, str(chars)), name=self._s.name, device=self._s.device)

    def strip_chars_start(self, chars=" \t\r\n"):
        """Polars alias for lstrip()."""
        return self.lstrip(chars)

    def rstrip(self, chars=" \t\r\n"):
        """Strip trailing characters."""
        return Series(_openkl.str_rstrip(self._s._col, str(chars)), name=self._s.name, device=self._s.device)

    def strip_chars_end(self, chars=" \t\r\n"):
        """Polars alias for rstrip()."""
        return self.rstrip(chars)

    def pad_start(self, target_len, fill_char=" "):
        """Left-pad string to target_len."""
        fc = str(fill_char)[0] if fill_char else " "
        return Series(_openkl.str_pad_start(self._s._col, int(target_len), fc), name=self._s.name, device=self._s.device)

    def rjust(self, width, fillchar=" "):
        """Pandas alias for pad_start."""
        return self.pad_start(width, fillchar)

    def pad_end(self, target_len, fill_char=" "):
        """Right-pad string to target_len."""
        fc = str(fill_char)[0] if fill_char else " "
        return Series(_openkl.str_pad_end(self._s._col, int(target_len), fc), name=self._s.name, device=self._s.device)

    def ljust(self, width, fillchar=" "):
        """Pandas alias for pad_end."""
        return self.pad_end(width, fillchar)

    def zfill(self, width):
        """Pad string on the left with zeros, handling signs."""
        return Series(_openkl.str_zfill(self._s._col, int(width)), name=self._s.name, device=self._s.device)

    def count_matches(self, pat, regex=False):
        """Count occurrences of pattern in each string."""
        return Series(_openkl.str_count_matches(self._s._col, str(pat), bool(regex)), name=f"{self._s.name}_count", device=self._s.device)

    def count(self, pat):
        """Pandas/Polars alias for count_matches."""
        return self.count_matches(pat)

class Rolling:
    """Sliding window calculation over Series."""
    def __init__(self, series, window, min_periods=None):
        self._s = series
        self._window = int(window)
        self._min_periods = int(min_periods) if min_periods is not None else 0

    def mean(self):
        col = _openkl.rolling_mean(self._s._col, self._window, self._min_periods)
        return Series(col, name=self._s.name, device=self._s.device)

    def sum(self):
        col = _openkl.rolling_sum(self._s._col, self._window, self._min_periods)
        return Series(col, name=self._s.name, device=self._s.device)

    def min(self):
        col = _openkl.rolling_min(self._s._col, self._window, self._min_periods)
        return Series(col, name=self._s.name, device=self._s.device)

    def max(self):
        col = _openkl.rolling_max(self._s._col, self._window, self._min_periods)
        return Series(col, name=self._s.name, device=self._s.device)

    def std(self, ddof=1):
        col = _openkl.rolling_std(self._s._col, self._window, self._min_periods, int(ddof))
        return Series(col, name=self._s.name, device=self._s.device)

    def var(self, ddof=1):
        col = _openkl.rolling_var(self._s._col, self._window, self._min_periods, int(ddof))
        return Series(col, name=self._s.name, device=self._s.device)

    def quantile(self, quantile=0.5, interpolation="linear"):
        """Sliding rolling quantile calculation."""
        col = _openkl.rolling_quantile(self._s._col, self._window, float(quantile), self._min_periods, str(interpolation))
        return Series(col, name=self._s.name, device=self._s.device)

class ExponentialMovingWindow:
    """Exponential weighted moving window calculation over Series."""
    def __init__(self, series, com=None, span=None, halflife=None, alpha=None, min_periods=0, adjust=True, ignore_na=False):
        self._s = series
        self._min_periods = int(min_periods) if min_periods is not None else 0
        self._adjust = bool(adjust)
        self._ignore_na = bool(ignore_na)

        count = sum(x is not None for x in (com, span, halflife, alpha))
        if count > 1:
            raise ValueError("Must pass only one of com, span, halflife, or alpha")
        if alpha is not None:
            self._alpha = float(alpha)
        elif span is not None:
            if span < 1:
                raise ValueError("span must be >= 1")
            self._alpha = 2.0 / (float(span) + 1.0)
        elif com is not None:
            if com < 0:
                raise ValueError("com must be >= 0")
            self._alpha = 1.0 / (1.0 + float(com))
        elif halflife is not None:
            if halflife <= 0:
                raise ValueError("halflife must be > 0")
            self._alpha = 1.0 - float(np.exp(-np.log(2.0) / float(halflife)))
        else:
            raise ValueError("Must pass one of com, span, halflife, or alpha")

        if not (0.0 < self._alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {self._alpha}")

    def mean(self):
        col = _openkl.ewm_mean(self._s._col, self._alpha, self._adjust, self._min_periods, self._ignore_na)
        return Series(col, name=self._s.name, device=self._s.device)

    def var(self, bias=False):
        col = _openkl.ewm_var(self._s._col, self._alpha, self._adjust, bool(bias), self._min_periods, self._ignore_na)
        return Series(col, name=self._s.name, device=self._s.device)

    def std(self, bias=False):
        col = _openkl.ewm_std(self._s._col, self._alpha, self._adjust, bool(bias), self._min_periods, self._ignore_na)
        return Series(col, name=self._s.name, device=self._s.device)

def Categorical(values, categories=None, ordered=False, dtype=None, name=None, device="auto"):
    """Construct an OpenKL Categorical Series with dictionary encoding."""
    from .categorical import Categorical as _cat
    return _cat(values, categories=categories, ordered=ordered, dtype=dtype, name=name, device=device)



from ..device_context import _guard_methods
_guard_methods(Series, allow={"to_numpy", "to_list", "tolist", "to_pandas", "to_arrow",
    "copy", "item", "from_arrow", "from_pandas"})
