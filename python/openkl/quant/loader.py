"""
OpenKL Quantized Model Loader & Serving Engine (Track N, Phase 275).

Provides container classes for quantized linear layer weights, quantized model
archives, and execution dispatch for mixed-precision linear inference.
"""

from typing import Optional, List, Any
from ..ndarray import NDArray
try:
    from .. import _openkl
except ImportError:
    import _openkl


def _to_handle(x: Any, dtype: Optional[str] = "float32"):
    if x is None:
        return None
    from ..numpy import asarray
    if isinstance(x, NDArray):
        arr = x
        if dtype and arr.dtype != dtype:
            arr = arr.astype(dtype)
    else:
        arr = asarray(x, dtype=dtype)
    return arr._handle


def _parse_quant_method(method: Any) -> Any:
    if isinstance(method, _openkl.QuantMethod):
        return method
    m = str(method).lower()
    if m == "awq":
        return _openkl.QuantMethod.AWQ
    elif m == "gptq":
        return _openkl.QuantMethod.GPTQ
    elif m == "smoothquant":
        return _openkl.QuantMethod.SmoothQuant
    elif m == "gguf":
        return _openkl.QuantMethod.GGUF
    raise ValueError(f"Unknown quant method: {method}")


class QuantizedLinearWeights:
    """Structure storing packed weights, scales, zero points, bias, and metadata."""
    def __init__(self, handle=None, *, qweight=None, scales=None, zeros=None,
                 bias=None, in_features: int = 0, out_features: int = 0,
                 bits: int = 4, group_size: int = 128, method: str = "awq"):
        if handle is not None:
            self._handle = handle
        else:
            self._handle = _openkl.QuantizedLinearWeights()
            if qweight is not None:
                self._handle.qweight = _to_handle(qweight, "uint8")
            if scales is not None:
                self._handle.scales = _to_handle(scales, "float32")
            if zeros is not None:
                self._handle.zeros = _to_handle(zeros, "float32")
            if bias is not None:
                self._handle.bias = _to_handle(bias, "float32")
            self._handle.in_features = int(in_features)
            self._handle.out_features = int(out_features)
            self._handle.bits = int(bits)
            self._handle.group_size = int(group_size)
            self._handle.method = _parse_quant_method(method)

    @property
    def qweight(self) -> NDArray:
        return NDArray(self._handle.qweight)

    @qweight.setter
    def qweight(self, val: Any):
        self._handle.qweight = _to_handle(val, "uint8")

    @property
    def scales(self) -> NDArray:
        return NDArray(self._handle.scales)

    @scales.setter
    def scales(self, val: Any):
        self._handle.scales = _to_handle(val, "float32")

    @property
    def zeros(self) -> Optional[NDArray]:
        z = self._handle.zeros
        return NDArray(z) if z is not None else None

    @zeros.setter
    def zeros(self, val: Optional[Any]):
        self._handle.zeros = _to_handle(val, "float32") if val is not None else None

    @property
    def bias(self) -> Optional[NDArray]:
        b = self._handle.bias
        return NDArray(b) if b is not None else None

    @bias.setter
    def bias(self, val: Optional[Any]):
        self._handle.bias = _to_handle(val, "float32") if val is not None else None

    @property
    def in_features(self) -> int:
        return self._handle.in_features

    @in_features.setter
    def in_features(self, val: int):
        self._handle.in_features = int(val)

    @property
    def out_features(self) -> int:
        return self._handle.out_features

    @out_features.setter
    def out_features(self, val: int):
        self._handle.out_features = int(val)

    @property
    def bits(self) -> int:
        return self._handle.bits

    @bits.setter
    def bits(self, val: int):
        self._handle.bits = int(val)

    @property
    def group_size(self) -> int:
        return self._handle.group_size

    @group_size.setter
    def group_size(self, val: int):
        self._handle.group_size = int(val)

    @property
    def method(self) -> str:
        m = self._handle.method
        if m == _openkl.QuantMethod.AWQ:
            return "awq"
        elif m == _openkl.QuantMethod.GPTQ:
            return "gptq"
        elif m == _openkl.QuantMethod.SmoothQuant:
            return "smoothquant"
        elif m == _openkl.QuantMethod.GGUF:
            return "gguf"
        return str(m)

    @method.setter
    def method(self, val: Any):
        self._handle.method = _parse_quant_method(val)

    def __repr__(self) -> str:
        return (f"QuantizedLinearWeights(in_features={self.in_features}, "
                f"out_features={self.out_features}, bits={self.bits}, "
                f"group_size={self.group_size}, method='{self.method}')")


class QuantizedModelArchive:
    """Archive container managing multiple quantized layers."""
    def __init__(self, handle=None):
        if handle is not None:
            self._handle = handle
        else:
            self._handle = _openkl.QuantizedModelArchive()

    def add_layer(self, name: str, layer: QuantizedLinearWeights) -> None:
        self._handle.add_layer(str(name), layer._handle)

    def get_layer(self, name: str) -> QuantizedLinearWeights:
        return QuantizedLinearWeights(self._handle.get_layer(str(name)))

    def has_layer(self, name: str) -> bool:
        return self._handle.has_layer(str(name))

    def layer_names(self) -> List[str]:
        return self._handle.layer_names()

    @property
    def num_layers(self) -> int:
        return self._handle.num_layers()

    def __len__(self) -> int:
        return self.num_layers

    def __getitem__(self, name: str) -> QuantizedLinearWeights:
        return self.get_layer(name)

    def __setitem__(self, name: str, layer: QuantizedLinearWeights):
        self.add_layer(name, layer)

    def __contains__(self, name: str) -> bool:
        return self.has_layer(name)


def quantized_linear_forward(x: Any, weights: QuantizedLinearWeights) -> NDArray:
    """
    Execute high-performance quantized linear forward pass for 1D, 2D, or 3D input.
    
    Args:
        x: Input tensor [K], [B, K], or [B, L, K]
        weights: QuantizedLinearWeights struct
        
    Returns:
        Output tensor matching batch/sequence dimensions [M], [B, M], or [B, L, M]
    """
    h_x = _to_handle(x, "float32")
    res = _openkl.quantized_linear_forward(h_x, weights._handle)
    return NDArray(res)
