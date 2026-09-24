import numpy as np
try:
    from . import _openkl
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
    return _openkl.DeviceType.Auto

class Series:
    """
    OpenKL hardware-accelerated 1D columnar Series.
    Designed for fast analytics on Apple Silicon (Metal) and multi-core CPUs.
    """
    def __init__(self, data, name=None, device="auto"):
        self._name = name or ""
        dev = _parse_device(device)

        if isinstance(data, _openkl.Column):
            self._col = data
            if name:
                self._col.set_name(name)
        else:
            if not isinstance(data, np.ndarray):
                # Default floating-point lists to float32 for maximum GPU throughput
                data = np.asarray(data)
                if data.dtype == np.float64:
                    data = data.astype(np.float32)
                elif data.dtype == np.int64:
                    data = data.astype(np.int32)

            if not data.flags['C_CONTIGUOUS']:
                data = np.ascontiguousarray(data)

            self._col = _openkl.Column.from_numpy(data, dev, self._name)

    @property
    def name(self):
        return self._col.name()

    @name.setter
    def name(self, val):
        self._col.set_name(str(val))

    @property
    def dtype(self):
        return self._col.type()

    @property
    def device(self):
        return str(self._col.device()).replace("DeviceType.", "")

    def __len__(self):
        return self._col.size()

    def sum(self, device="auto"):
        """Calculate the sum of elements, accelerated via Metal or CPU SIMD."""
        dev = _parse_device(device)
        return _openkl.sum(self._col, dev)

    def mean(self, device="auto"):
        """Calculate the mean of elements."""
        dev = _parse_device(device)
        return _openkl.mean(self._col, dev)

    def __add__(self, other):
        if isinstance(other, Series):
            res_col = _openkl.add(self._col, other._col, _openkl.DeviceType.Auto)
            return Series(res_col, name=self.name)
        elif isinstance(other, (int, float)):
            res_col = _openkl.add_scalar(self._col, float(other), _openkl.DeviceType.Auto)
            return Series(res_col, name=self.name)
        return NotImplemented

    def __radd__(self, other):
        return self.__add__(other)

    def __gt__(self, threshold):
        if isinstance(threshold, (int, float)):
            mask_col = _openkl.greater_than(self._col, float(threshold), _openkl.DeviceType.Auto)
            return Series(mask_col, name=f"{self.name}_gt")
        return NotImplemented

    def filter(self, mask):
        """Filter rows according to a boolean mask Series."""
        if isinstance(mask, Series):
            filtered = _openkl.filter(self._col, mask._col)
            return Series(filtered, name=self.name)
        raise TypeError("mask must be an OpenKL Series")

    def __getitem__(self, key):
        if isinstance(key, Series):
            return self.filter(key)
        raise NotImplementedError("Arbitrary indexing not yet implemented")

    def to_numpy(self):
        """Return as a NumPy array."""
        return self._col.to_numpy()

    def to_list(self):
        """Return as a standard Python list."""
        return self._col.to_list()

    def __repr__(self):
        return self._col.to_string(10)
