"""
openkl.numpy: Hardware-Accelerated Array Computing Engine.
Written 100% from scratch in C++20 with 64-byte aligned SIMD memory,
Metal/CUDA acceleration, and zero dependency on NumPy runtime.
"""

from typing import Any, Union, Tuple, List, Optional
from ..ndarray import NDArray

ndarray = NDArray

# Standard data types
float64 = "float64"
float32 = "float32"
float16 = "float16"
bfloat16 = "bfloat16"
bf16 = "bfloat16"
fp8_e4m3 = "fp8_e4m3"
fp8_e5m2 = "fp8_e5m2"
int4 = "int4"
int64 = "int64"
int32 = "int32"
int16 = "int16"
int8 = "int8"
uint64 = "uint64"
uint32 = "uint32"
uint16 = "uint16"
uint8 = "uint8"
bool_ = "bool"

_DEFAULT_DEVICE: str = "cpu"

def set_device(device: str) -> None:
    """Set global default device for array allocations and operations ('cpu', 'gpu', 'metal', 'cuda', 'auto')."""
    global _DEFAULT_DEVICE
    dev = str(device).lower().strip()
    if dev in ("gpu", "metal", "cuda", "cpu", "auto"):
        _DEFAULT_DEVICE = dev
    else:
        raise ValueError(f"Unknown device: {device}. Supported: 'cpu', 'gpu', 'metal', 'cuda', 'auto'")

def get_device() -> str:
    """Get the current default execution device."""
    return _DEFAULT_DEVICE

class _DeviceContext:
    def __init__(self, device: str):
        self.device = str(device).lower().strip()
        self.prev = None

    def __enter__(self):
        self.prev = get_device()
        set_device(self.device)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        set_device(self.prev)

def device(dev: str) -> _DeviceContext:
    """Scoped context manager for device placement: `with okl.device('gpu'):`"""
    return _DeviceContext(dev)

def get_device_thresholds() -> dict:
    """Get the current adaptive workload thresholds for 'auto' dispatch."""
    from .. import _openkl
    return _openkl.device_dispatcher_get_thresholds()

def set_device_thresholds(elementwise: Optional[int] = None, 
                          reduction: Optional[int] = None, 
                          gemm: Optional[int] = None, 
                          allocation: Optional[int] = None) -> None:
    """Configure adaptive workload dispatch thresholds."""
    from .. import _openkl
    current = get_device_thresholds()
    _openkl.device_dispatcher_set_thresholds(
        elementwise if elementwise is not None else current["elementwise"],
        reduction if reduction is not None else current["reduction"],
        gemm if gemm is not None else current["gemm"],
        allocation if allocation is not None else current["allocation"]
    )

def reset_device_thresholds() -> None:
    """Reset adaptive workload dispatch thresholds to factory defaults."""
    from .. import _openkl
    _openkl.device_dispatcher_reset_thresholds()

import array as _py_array

def _shape_and_flatten(obj: Any) -> Tuple[Tuple[int, ...], List[Any]]:
    if not isinstance(obj, (list, tuple, range)):
        return (), [obj]
    if len(obj) == 0:
        return (0,), []
    shape = [len(obj)]
    first_sub = obj[0]
    if isinstance(first_sub, (list, tuple, range)):
        sub_shape, _ = _shape_and_flatten(first_sub)
        shape.extend(sub_shape)
    flat: List[Any] = []
    def _flat_rec(o: Any) -> None:
        for item in o:
            if isinstance(item, (list, tuple, range)):
                _flat_rec(item)
            else:
                flat.append(item)
    _flat_rec(obj)
    return tuple(shape), flat

def array(object: Any, 
          dtype: Optional[str] = None, 
          copy: bool = True, 
          device: Optional[str] = None, 
          order: str = "C",
          requires_grad: bool = False) -> NDArray:
    """
    Create an OpenKL NDArray from any sequence, buffer, or array.
    100% standalone implementation with zero runtime dependency on NumPy.
    """
    dev = device if device is not None else get_device()
    if isinstance(object, NDArray):
        if copy:
            arr = NDArray.from_buffer(object._handle, dtype=dtype or object.dtype, device=dev, copy=True)
            arr.requires_grad = requires_grad
            return arr
        object.requires_grad = requires_grad
        return object

    if hasattr(object, "_col"):
        arr = NDArray.from_column(object._col)
        if dtype and arr.dtype != dtype:
            arr = arr.astype(dtype)
        arr.requires_grad = requires_grad
        return arr


    if hasattr(object, "__array_interface__"):
        arr = NDArray.from_buffer(object, dtype="", device=dev, copy=copy)
        if dtype and arr.dtype != str(dtype).lower():
            arr = arr.astype(str(dtype).lower())
        arr.requires_grad = requires_grad
        return arr

    if isinstance(object, (bytes, bytearray, memoryview)):
        arr = NDArray.from_buffer(object, dtype=dtype or "", device=dev, copy=copy)
        arr.requires_grad = requires_grad
        return arr

    if hasattr(object, "__dlpack__"):
        arr = NDArray.from_dlpack(object)
        if dtype and arr.dtype != dtype:
            arr = arr.astype(dtype)
        if copy:
            arr = arr.copy()
        if dev and dev.lower() != "cpu":
            arr = arr.to_device(dev)
        arr.requires_grad = requires_grad
        return arr

    shape, flat = _shape_and_flatten(object)
    if len(flat) == 0:
        return empty(shape, dtype=dtype or "float64", device=device, order=order)

    if dtype is None:
        if all(isinstance(x, bool) for x in flat):
            target_dt = "bool"
        elif all(isinstance(x, int) and not isinstance(x, bool) for x in flat):
            target_dt = "int64"
        elif any(isinstance(x, float) for x in flat):
            target_dt = "float64"
        else:
            target_dt = "float64"
    else:
        target_dt = str(dtype).lower()

    if target_dt == "float64":
        buf = _py_array.array('d', [float(x) for x in flat])
    elif target_dt in ("float16", "f2", "half"):
        import struct as _py_struct
        raw_bytes = _py_struct.pack(f"{len(flat)}e", *[float(x) for x in flat])
        buf = memoryview(raw_bytes).cast("e")
        target_dt = "float16"
    elif target_dt in ("bfloat16", "bf16", "b2"):
        import struct as _py_struct
        uint16_vals = []
        for x in flat:
            f = float(x)
            u32 = _py_struct.unpack("<I", _py_struct.pack("<f", f))[0]
            lsb = (u32 >> 16) & 1
            rounding_bias = 0x7FFF + lsb
            u32 = (u32 + rounding_bias) & 0xFFFFFFFF
            uint16_vals.append((u32 >> 16) & 0xFFFF)
        raw_bytes = _py_struct.pack(f"<{len(uint16_vals)}H", *uint16_vals)
        buf = memoryview(raw_bytes).cast("H")
        target_dt = "bfloat16"
    elif target_dt in ("fp8_e4m3", "fp8_e4m3fn", "e4m3"):
        import struct as _py_struct
        bytes_vals = []
        for x in flat:
            f = float(x)
            u = _py_struct.unpack("<I", _py_struct.pack("<f", f))[0]
            sign = (u >> 24) & 0x80
            exp = ((u >> 23) & 0xFF) - 127 + 7
            mant = (u & 0x7FFFFF) >> 20
            if exp <= 0:
                b = sign
            elif exp >= 15:
                b = sign | 0x7E
            else:
                b = sign | (exp << 3) | (mant & 0x07)
            bytes_vals.append(b)
        raw_bytes = _py_struct.pack(f"{len(bytes_vals)}B", *bytes_vals)
        buf = memoryview(raw_bytes).cast("B")
        target_dt = "fp8_e4m3"
    elif target_dt in ("fp8_e5m2", "e5m2"):
        import struct as _py_struct
        bytes_vals = []
        for x in flat:
            f = float(x)
            u = _py_struct.unpack("<I", _py_struct.pack("<f", f))[0]
            sign = (u >> 24) & 0x80
            exp = ((u >> 23) & 0xFF) - 127 + 15
            mant = (u & 0x7FFFFF) >> 21
            if exp <= 0:
                b = sign
            elif exp >= 31:
                b = sign | 0x7B
            else:
                b = sign | (exp << 2) | (mant & 0x03)
            bytes_vals.append(b)
        raw_bytes = _py_struct.pack(f"{len(bytes_vals)}B", *bytes_vals)
        buf = memoryview(raw_bytes).cast("B")
        target_dt = "fp8_e5m2"
    elif target_dt == "float32":
        buf = _py_array.array('f', [float(x) for x in flat])
    elif target_dt == "int64":
        buf = _py_array.array('q', [int(x) for x in flat])
    elif target_dt == "int32":
        buf = _py_array.array('i', [int(x) for x in flat])
    elif target_dt == "int16":
        buf = _py_array.array('h', [int(x) for x in flat])
    elif target_dt == "int8":
        buf = _py_array.array('b', [int(x) for x in flat])
    elif target_dt == "uint64":
        buf = _py_array.array('Q', [int(x) for x in flat])
    elif target_dt == "uint32":
        buf = _py_array.array('I', [int(x) for x in flat])
    elif target_dt == "uint16":
        buf = _py_array.array('H', [int(x) for x in flat])
    elif target_dt == "uint8":
        buf = _py_array.array('B', [int(x) for x in flat])
    elif target_dt in ("bool", "bool_"):
        buf = _py_array.array('B', [1 if x else 0 for x in flat])
        target_dt = "bool"
    else:
        buf = _py_array.array('d', [float(x) for x in flat])

    arr = NDArray.from_buffer(buf, dtype=target_dt, device=dev, copy=True)
    if len(shape) > 1 or shape == ():
        arr = arr.reshape(shape)
    if order == "F":
        arr = arr.asfortranarray()
    arr.requires_grad = requires_grad
    return arr

def zeros(shape: Union[int, Tuple[int, ...], List[int]], 
          dtype: str = "float64", 
          device: Optional[str] = None,
          requires_grad: bool = False) -> NDArray:
    dev = device if device is not None else get_device()
    arr = NDArray.zeros(shape, dtype=dtype, device=dev)
    arr.requires_grad = requires_grad
    return arr

def ones(shape: Union[int, Tuple[int, ...], List[int]], 
         dtype: str = "float64", 
         device: Optional[str] = None,
         requires_grad: bool = False) -> NDArray:
    dev = device if device is not None else get_device()
    arr = NDArray.ones(shape, dtype=dtype, device=dev)
    arr.requires_grad = requires_grad
    return arr

def empty(shape: Union[int, Tuple[int, ...], List[int]], 
          dtype: str = "float64", 
          device: Optional[str] = None, 
          order: str = "C") -> NDArray:
    dev = device if device is not None else get_device()
    return NDArray.create(shape, dtype=dtype, device=dev, fortran_order=(order == "F"))

def full(shape: Union[int, Tuple[int, ...], List[int]], 
         fill_value: Any, 
         dtype: Optional[str] = None, 
         device: Optional[str] = None) -> NDArray:
    """Return a new array of given shape and type, filled with fill_value."""
    dev = device if device is not None else get_device()
    arr = zeros(shape, dtype=dtype or "float64", device=dev)
    if fill_value != 0:
        arr = arr + fill_value
    return arr

def full_like(a: Any, 
              fill_value: Any, 
              dtype: Optional[str] = None, 
              device: Optional[str] = None) -> NDArray:
    """Return a full array with the same shape and type as a given array."""
    arr = asarray(a)
    return full(arr.shape, fill_value, dtype=dtype or arr.dtype, device=device or arr.device)


def arange(*args: Any, dtype: Optional[str] = None) -> NDArray:
    import math
    if len(args) == 1:
        st, sp, sk = 0.0, float(args[0]), 1.0
    elif len(args) == 2:
        st, sp, sk = float(args[0]), float(args[1]), 1.0
    elif len(args) == 3:
        st, sp, sk = float(args[0]), float(args[1]), float(args[2])
    else:
        raise ValueError("arange: invalid number of arguments")
    n_count = int(math.ceil((sp - st) / sk))
    n = n_count if n_count > 0 else 0
    vals = [st + i * sk for i in range(n)]
    dt = dtype or ("int64" if all(float(x).is_integer() for x in [st, sk]) else "float64")
    return array(vals, dtype=dt)

def linspace(start: float, stop: float, num: int = 50, endpoint: bool = True, dtype: Optional[str] = None) -> NDArray:
    if num <= 0:
        return empty(0, dtype=dtype or "float64")
    if num == 1:
        return array([float(start)], dtype=dtype or "float64")
    step = (float(stop) - float(start)) / (num - 1 if endpoint else num)
    vals = [float(start) + i * step for i in range(num)]
    return array(vals, dtype=dtype or "float64")

def asarray(a: Any, dtype: Optional[str] = None, device: Optional[str] = None) -> NDArray:
    if isinstance(a, NDArray) and (dtype is None or a.dtype == dtype) and (device is None or a.device == device):
        return a
    return array(a, dtype=dtype, copy=False, device=device)

def ascontiguousarray(a: Any) -> NDArray:
    if isinstance(a, NDArray):
        return a.ascontiguousarray()
    return asarray(a).ascontiguousarray()

def asfortranarray(a: Any) -> NDArray:
    """
    Phase 107: Return an array (dimension >= 1) laid out in Fortran order in memory.
    """
    if isinstance(a, NDArray):
        return a.asfortranarray()
    return asarray(a).asfortranarray()

def from_dlpack(x: Any) -> NDArray:
    """
    Zero-copy ingestion of an array conforming to the Python DLPack data interchange standard
    (PyTorch, JAX, CuPy, NumPy 2.x, Polars, etc.).
    """
    return NDArray.from_dlpack(x)

def from_torch(tensor: Any) -> NDArray:
    """Zero-copy import from PyTorch tensor via DLPack."""
    return NDArray.from_torch(tensor)

def from_jax(arr: Any) -> NDArray:
    """Zero-copy import from JAX array via DLPack."""
    return NDArray.from_jax(arr)

def swapaxes(a: Any, axis1: int, axis2: int) -> NDArray:
    """
    Phase 107: Interchange two axes of an array.
    """
    if isinstance(a, NDArray):
        return a.swapaxes(axis1, axis2)
    return asarray(a).swapaxes(axis1, axis2)

def save(file: str, arr: Any) -> None:
    """
    Phase 108: Save an array to a binary file in NumPy .npy format.
    """
    from .. import _openkl
    if not isinstance(arr, NDArray):
        arr = asarray(arr)
    _openkl.save_npy(str(file), arr._handle)

def load(file: str, mmap_mode: Optional[str] = None) -> Any:
    """
    Phase 108/181: Load an array from a .npy file or archive from a .npz file.
    When mmap_mode is given ('r', 'r+', etc.), memory-maps the file with zero-copy.
    """
    if str(file).endswith(".npz"):
        from ..safetensors import load_npz
        return load_npz(str(file))
    from .. import _openkl
    use_mmap = (mmap_mode is not None)
    handle = _openkl.load_npy(str(file), use_mmap)
    return NDArray(handle)

def reshape(a: Any, newshape: Any) -> NDArray:
    if isinstance(a, NDArray):
        return a.reshape(newshape)
    return asarray(a).reshape(newshape)

def broadcast_to(array: Any, shape: Any) -> NDArray:
    """
    Phase 111: Broadcast an array to a new shape.
    """
    if not isinstance(array, NDArray):
        array = asarray(array)
    return array.broadcast_to(shape)

def broadcast_arrays(*args: Any) -> Tuple[NDArray, ...]:
    """
    Phase 111: Broadcast any number of arrays against one another.
    """
    from .. import _openkl
    arrs = [asarray(a) for a in args]
    if len(arrs) == 0:
        return ()
    if len(arrs) == 1:
        return (arrs[0],)
    
    # Compute combined common shape
    curr_shape = list(arrs[0].shape)
    for a in arrs[1:]:
        curr_shape = _openkl.broadcast_shapes(curr_shape, list(a.shape))
    return tuple(a.broadcast_to(curr_shape) for a in arrs)

# Phase 112–114: Universal Arithmetic Functions
def add(x1: Any, x2: Any) -> NDArray:
    a = asarray(x1) if not isinstance(x1, NDArray) else x1
    return a + x2

def subtract(x1: Any, x2: Any) -> NDArray:
    a = asarray(x1) if not isinstance(x1, NDArray) else x1
    return a - x2

def multiply(x1: Any, x2: Any) -> NDArray:
    a = asarray(x1) if not isinstance(x1, NDArray) else x1
    return a * x2

def divide(x1: Any, x2: Any) -> NDArray:
    a = asarray(x1) if not isinstance(x1, NDArray) else x1
    return a / x2

def true_divide(x1: Any, x2: Any) -> NDArray:
    return divide(x1, x2)

def floor_divide(x1: Any, x2: Any) -> NDArray:
    a = asarray(x1) if not isinstance(x1, NDArray) else x1
    return a // x2

def remainder(x1: Any, x2: Any) -> NDArray:
    a = asarray(x1) if not isinstance(x1, NDArray) else x1
    return a % x2

def mod(x1: Any, x2: Any) -> NDArray:
    return remainder(x1, x2)

def power(x1: Any, x2: Any) -> NDArray:
    a = asarray(x1) if not isinstance(x1, NDArray) else x1
    return a ** x2

def negative(x: Any) -> NDArray:
    a = asarray(x) if not isinstance(x, NDArray) else x
    return -a

def absolute(x: Any) -> NDArray:
    a = asarray(x) if not isinstance(x, NDArray) else x
    return abs(a)

def transpose(a: Any, axes: Optional[List[int]] = None) -> NDArray:
    if isinstance(a, NDArray):
        return a.transpose(axes or [])
    return asarray(a).transpose(axes or [])

def promote_types(type1: str, type2: str) -> str:
    """
    Phase 106: Returns the data type with the smallest size and smallest scalar kind
    to which both type1 and type2 can safely be cast.
    """
    from .. import _openkl
    return _openkl.promote_types(str(type1).lower(), str(type2).lower())

def can_cast(from_: str, to: str, casting: str = "safe") -> bool:
    """
    Phase 106: Returns True if cast between data types can occur according to the casting rule.
    """
    from .. import _openkl
    return _openkl.can_cast(str(from_).lower(), str(to).lower(), str(casting).lower())

# Phase 115: Transcendental Math Functions
def sin(x: Any) -> NDArray: return asarray(x).sin()
def cos(x: Any) -> NDArray: return asarray(x).cos()
def tan(x: Any) -> NDArray: return asarray(x).tan()
def arcsin(x: Any) -> NDArray: return asarray(x).arcsin()
def arccos(x: Any) -> NDArray: return asarray(x).arccos()
def arctan(x: Any) -> NDArray: return asarray(x).arctan()
def exp(x: Any) -> NDArray: return asarray(x).exp()
def log(x: Any) -> NDArray: return asarray(x).log()
def log2(x: Any) -> NDArray: return asarray(x).log2()
def log10(x: Any) -> NDArray: return asarray(x).log10()
def sqrt(x: Any) -> NDArray: return asarray(x).sqrt()
def sinh(x: Any) -> NDArray: return asarray(x).sinh()
def cosh(x: Any) -> NDArray: return asarray(x).cosh()
def tanh(x: Any) -> NDArray: return asarray(x).tanh()

# Phase 116: Comparisons, Bitwise Operators & Where
def equal(x1: Any, x2: Any) -> NDArray: return asarray(x1) == x2
def not_equal(x1: Any, x2: Any) -> NDArray: return asarray(x1) != x2
def less(x1: Any, x2: Any) -> NDArray: return asarray(x1) < x2
def less_equal(x1: Any, x2: Any) -> NDArray: return asarray(x1) <= x2
def greater(x1: Any, x2: Any) -> NDArray: return asarray(x1) > x2
def greater_equal(x1: Any, x2: Any) -> NDArray: return asarray(x1) >= x2

def bitwise_and(x1: Any, x2: Any) -> NDArray: return asarray(x1) & x2
def bitwise_or(x1: Any, x2: Any) -> NDArray: return asarray(x1) | x2
def bitwise_xor(x1: Any, x2: Any) -> NDArray: return asarray(x1) ^ x2
def invert(x: Any) -> NDArray: return ~asarray(x)
def bitwise_not(x: Any) -> NDArray: return ~asarray(x)
def left_shift(x1: Any, x2: Any) -> NDArray: return asarray(x1) << x2
def right_shift(x1: Any, x2: Any) -> NDArray: return asarray(x1) >> x2

def nonzero(a: Any) -> Tuple[NDArray, ...]:
    """
    Return the indices of the elements that are non-zero.
    Zero dependency on NumPy.
    """
    arr = asarray(a)
    shape = arr.shape
    ndim = len(shape)
    if ndim == 0:
        val = bool(memoryview(arr._handle).tolist())
        return (array([0], dtype="int64"),) if val else (array([], dtype="int64"),)

    flat_arr = arr.ravel()
    flat_list = memoryview(flat_arr._handle).tolist()
    nz_indices = [i for i, x in enumerate(flat_list) if x != 0 and x is not False]

    if ndim == 1:
        return (array(nz_indices, dtype="int64"),)

    coords: List[List[int]] = [[] for _ in range(ndim)]
    for idx in nz_indices:
        rem = idx
        for d in range(ndim - 1, -1, -1):
            dim_size = shape[d]
            coords[d].append(rem % dim_size)
            rem //= dim_size
    return tuple(array(c, dtype="int64") for c in coords)

def where(condition: Any, x: Any = None, y: Any = None) -> Union[NDArray, Tuple[NDArray, ...]]:
    from .. import _openkl
    cond = asarray(condition)
    if x is None and y is None:
        return nonzero(cond)
    x_arr = asarray(x)
    y_arr = asarray(y)
    return NDArray(_openkl.ndarray_where(cond._handle, x_arr._handle, y_arr._handle))

def maximum(x1: Any, x2: Any) -> NDArray:
    a1 = asarray(x1)
    a2 = asarray(x2)
    return where(a1 >= a2, a1, a2)

def minimum(x1: Any, x2: Any) -> NDArray:
    a1 = asarray(x1)
    a2 = asarray(x2)
    return where(a1 <= a2, a1, a2)

# Phase 117: Custom Function Vectorizer
class vectorize:
    """
    Phase 117: Custom Python UFunc Vectorization.
    Directly leverages C++ SIMD arithmetic operator vectorization over OpenKL NDArray buffers.
    """
    def __init__(self, pyfunc: Any, otypes: Optional[Any] = None):
        self.pyfunc = pyfunc
        self.otypes = otypes

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        converted_args = [asarray(a) if isinstance(a, (list, tuple, NDArray)) or hasattr(a, "__array_interface__") else a for a in args]
        if not any(isinstance(a, NDArray) for a in converted_args):
            return self.pyfunc(*args, **kwargs)
        try:
            res = self.pyfunc(*converted_args, **kwargs)
            if isinstance(res, NDArray):
                return res
            elif isinstance(res, (int, float, bool)):
                return asarray([res])
        except Exception:
            pass
        # Fallback elementwise iteration
        bc_args = broadcast_arrays(*[asarray(a) for a in converted_args])
        flat_arrays = [memoryview(a.ravel()._handle).tolist() for a in bc_args]
        out = [self.pyfunc(*elems) for elems in zip(*flat_arrays)]
        out_arr = array(out)
        return out_arr.reshape(bc_args[0].shape)

# Phase 118: Floating-Point Rounding & Clipping
def floor(x: Any) -> NDArray: return asarray(x).floor()
def ceil(x: Any) -> NDArray: return asarray(x).ceil()
def trunc(x: Any) -> NDArray: return asarray(x).trunc()
def round_(x: Any, decimals: int = 0) -> NDArray: return asarray(x).round()
def around(x: Any, decimals: int = 0) -> NDArray: return asarray(x).round()
def clip(a: Any, a_min: float, a_max: float) -> NDArray: return asarray(a).clip(a_min, a_max)
def copysign(x1: Any, x2: Any) -> NDArray: return asarray(x1).copysign(x2)

# Phase 119: Memory Aliasing Detection
def shares_memory(a: Any, b: Any) -> bool:
    if isinstance(a, NDArray) and isinstance(b, NDArray):
        return a.shares_memory_with(b)
    return False

def may_share_memory(a: Any, b: Any) -> bool:
    return shares_memory(a, b)

# Phase 120: Generalized Reductions
def sum(a: Any, axis: Any = None, keepdims: bool = False) -> NDArray:
    return asarray(a).sum(axis=axis, keepdims=keepdims)

def prod(a: Any, axis: Any = None, keepdims: bool = False) -> NDArray:
    return asarray(a).prod(axis=axis, keepdims=keepdims)

def amin(a: Any, axis: Any = None, keepdims: bool = False) -> NDArray:
    return asarray(a).min(axis=axis, keepdims=keepdims)

def amax(a: Any, axis: Any = None, keepdims: bool = False) -> NDArray:
    return asarray(a).max(axis=axis, keepdims=keepdims)

min = amin
max = amax

def mean(a: Any, axis: Any = None, keepdims: bool = False) -> NDArray:
    return asarray(a).mean(axis=axis, keepdims=keepdims)

def cumsum(a: Any, axis: Any = None) -> NDArray:
    return asarray(a).cumsum(axis=axis)

def outer(a: Any, b: Any) -> NDArray:
    from .. import _openkl
    return NDArray(_openkl.ndarray_outer(asarray(a)._handle, asarray(b)._handle))

# Module 3: Linear Algebra & Contractions (Phases 121–130)
from . import linalg

def matmul(x1: Any, x2: Any) -> NDArray:
    return asarray(x1).matmul(x2)

def dot(a: Any, b: Any) -> NDArray:
    return asarray(a).dot(b)

def vdot(a: Any, b: Any) -> NDArray:
    a_f = asarray(a).reshape([-1])
    b_f = asarray(b).reshape([-1])
    return dot(a_f, b_f)

def inner(a: Any, b: Any) -> NDArray:
    return dot(a, b)

def trace(a: Any, offset: int = 0, axis1: int = 0, axis2: int = 1) -> NDArray:
    return asarray(a).trace(offset, axis1, axis2)

def einsum(subscripts: str, *operands: Any) -> NDArray:
    from .. import _openkl
    ops = [asarray(o)._handle for o in operands]
    return NDArray(_openkl.linalg_einsum(subscripts, ops))

def tensordot(a: Any, b: Any, axes: Any = 2) -> NDArray:
    from . import linalg as _linalg
    return _linalg.tensordot(a, b, axes)

# Module 4: Structural, Reductions, Indexing & Sets (Phases 131–140)
def concatenate(arrays: Any, axis: int = 0) -> NDArray:
    from .. import _openkl
    arrs = [asarray(a)._handle for a in arrays]
    return NDArray(_openkl.ndarray_concatenate(arrs, axis))

def stack(arrays: Any, axis: int = 0) -> NDArray:
    from .. import _openkl
    arrs = [asarray(a)._handle for a in arrays]
    return NDArray(_openkl.ndarray_stack(arrs, axis))

def vstack(arrays: Any) -> NDArray:
    from .. import _openkl
    arrs = [asarray(a)._handle for a in arrays]
    return NDArray(_openkl.ndarray_vstack(arrs))

def hstack(arrays: Any) -> NDArray:
    from .. import _openkl
    arrs = [asarray(a)._handle for a in arrays]
    return NDArray(_openkl.ndarray_hstack(arrs))

def dstack(arrays: Any) -> NDArray:
    from .. import _openkl
    arrs = [asarray(a)._handle for a in arrays]
    return NDArray(_openkl.ndarray_dstack(arrs))

def split(ary: Any, indices_or_sections: Any, axis: int = 0) -> List[NDArray]:
    arr = asarray(ary)
    if isinstance(indices_or_sections, int):
        return [NDArray(h) for h in arr._handle.split_sections(indices_or_sections, axis)]
    else:
        cuts = [int(i) for i in indices_or_sections]
        return [NDArray(h) for h in arr._handle.split_indices(cuts, axis)]

def array_split(ary: Any, indices_or_sections: Any, axis: int = 0) -> List[NDArray]:
    return split(ary, indices_or_sections, axis)

def unique(ar: Any, return_index: bool = False, return_inverse: bool = False, return_counts: bool = False) -> Any:
    return asarray(ar).unique(return_index, return_inverse, return_counts)

def intersect1d(ar1: Any, ar2: Any, assume_unique: bool = False) -> NDArray:
    from .. import _openkl
    return NDArray(_openkl.ndarray_intersect1d(asarray(ar1)._handle, asarray(ar2)._handle, assume_unique))

def isin(element: Any, test_elements: Any) -> NDArray:
    from .. import _openkl
    return NDArray(_openkl.ndarray_isin(asarray(element)._handle, asarray(test_elements)._handle))

def setdiff1d(ar1: Any, ar2: Any, assume_unique: bool = False) -> NDArray:
    from .. import _openkl
    return NDArray(_openkl.ndarray_setdiff1d(asarray(ar1)._handle, asarray(ar2)._handle, assume_unique))

def union1d(ar1: Any, ar2: Any) -> NDArray:
    from .. import _openkl
    return NDArray(_openkl.ndarray_union1d(asarray(ar1)._handle, asarray(ar2)._handle))

def var(a: Any, axis: Any = None, ddof: int = 0, keepdims: bool = False) -> NDArray:
    return asarray(a).var(axis, ddof, keepdims)

def std(a: Any, axis: Any = None, ddof: int = 0, keepdims: bool = False) -> NDArray:
    return asarray(a).std(axis, ddof, keepdims)

def argmin(a: Any, axis: Any = None, keepdims: bool = False) -> NDArray:
    return asarray(a).argmin(axis, keepdims)

def argmax(a: Any, axis: Any = None, keepdims: bool = False) -> NDArray:
    return asarray(a).argmax(axis, keepdims)

def nanmin(a: Any, axis: Any = None, keepdims: bool = False) -> NDArray:
    return asarray(a).nanmin(axis, keepdims)

def nanmax(a: Any, axis: Any = None, keepdims: bool = False) -> NDArray:
    return asarray(a).nanmax(axis, keepdims)

def nanargmin(a: Any, axis: Any = None, keepdims: bool = False) -> NDArray:
    return asarray(a).nanargmin(axis, keepdims)

def nanargmax(a: Any, axis: Any = None, keepdims: bool = False) -> NDArray:
    return asarray(a).nanargmax(axis, keepdims)

def sort(a: Any, axis: int = -1, kind: str = "quicksort") -> NDArray:
    return asarray(a).sort(axis, kind)

def argsort(a: Any, axis: int = -1, kind: str = "quicksort") -> NDArray:
    return asarray(a).argsort(axis, kind)

def quantile(a: Any, q: float, axis: Any = None, keepdims: bool = False) -> NDArray:
    return asarray(a).quantile(q, axis, keepdims)

def percentile(a: Any, q: float, axis: Any = None, keepdims: bool = False) -> NDArray:
    return asarray(a).percentile(q, axis, keepdims)

def median(a: Any, axis: Any = None, keepdims: bool = False) -> NDArray:
    return asarray(a).median(axis, keepdims)

def cumprod(a: Any, axis: Any = None) -> NDArray:
    return asarray(a).cumprod(axis)

def cummin(a: Any, axis: Any = None) -> NDArray:
    return asarray(a).cummin(axis)

def cummax(a: Any, axis: Any = None) -> NDArray:
    return asarray(a).cummax(axis)

def ravel(a: Any) -> NDArray:
    return asarray(a).ravel()

def squeeze(a: Any, axis: Any = None) -> NDArray:
    return asarray(a).squeeze(axis)

def expand_dims(a: Any, axis: Any) -> NDArray:
    return asarray(a).expand_dims(axis)

# Module 5: Numerical & Signal Processing (Phases 146–149)
def convolve(a: Any, v: Any, mode: str = "full") -> NDArray:
    from .. import _openkl
    return NDArray(_openkl.signal_convolve(asarray(a)._handle, asarray(v)._handle, mode))

def correlate(a: Any, v: Any, mode: str = "valid") -> NDArray:
    from .. import _openkl
    return NDArray(_openkl.signal_correlate(asarray(a)._handle, asarray(v)._handle, mode))

def polyval(p: Any, x: Any) -> NDArray:
    from .. import _openkl
    return NDArray(_openkl.polyval(asarray(p)._handle, asarray(x)._handle))

def polyfit(x: Any, y: Any, deg: int) -> NDArray:
    from .. import _openkl
    return NDArray(_openkl.polyfit(asarray(x)._handle, asarray(y)._handle, deg))

def roots(p: Any) -> NDArray:
    from .. import _openkl
    return NDArray(_openkl.roots(asarray(p)._handle))

def diff(a: Any, n: int = 1, axis: int = -1) -> NDArray:
    from .. import _openkl
    return NDArray(_openkl.diff(asarray(a)._handle, n, axis))

def ediff1d(ary: Any) -> NDArray:
    from .. import _openkl
    return NDArray(_openkl.ediff1d(asarray(ary)._handle))

def gradient(f: Any) -> List[NDArray]:
    from .. import _openkl
    res = _openkl.gradient(asarray(f)._handle)
    return [NDArray(h) for h in res]

def interp(x: Any, xp: Any, fp: Any, left: float = 0.0, right: float = 0.0) -> NDArray:
    from .. import _openkl
    return NDArray(_openkl.interp(asarray(x)._handle, asarray(xp)._handle, asarray(fp)._handle, left, right))

# =========================================================================
# Module 7 / Track A: Low-Precision & LLM Quantization Engine (Phases 164–170)
# =========================================================================

import builtins as _builtins

def quantize_int8(arr: NDArray, symmetric: bool = True) -> Tuple[NDArray, float, int]:
    """
    Phase 166: 8-Bit Dynamic Range & INT8 Vector Quantization Engine.
    Quantizes a floating-point array to 8-bit signed integer format.
    Supports both symmetric (zero-point = 0) and asymmetric modes.
    Returns: (quantized_array, scale, zero_point)
    """
    def _flatten_all(lst):
        out = []
        for el in lst:
            if isinstance(el, list): out.extend(_flatten_all(el))
            else: out.append(float(el))
        return out
    flat_floats = _flatten_all(arr.tolist())
    if not flat_floats:
        return zeros(arr.shape, dtype="int8"), 1.0, 0
    
    if symmetric:
        max_abs = _builtins.max(_builtins.abs(x) for x in flat_floats)
        scale = max_abs / 127.0 if max_abs > 0.0 else 1.0
        zero_point = 0
        q_vals = [_builtins.max(-128, _builtins.min(127, int(_builtins.round(x / scale)))) for x in flat_floats]
    else:
        min_val = _builtins.min(flat_floats)
        max_val = _builtins.max(flat_floats)
        scale = (max_val - min_val) / 255.0 if max_val > min_val else 1.0
        zero_point = int(_builtins.round(-min_val / scale)) - 128
        q_vals = [_builtins.max(-128, _builtins.min(127, int(_builtins.round(x / scale)) + zero_point)) for x in flat_floats]
    
    q_arr = array(q_vals, dtype="int8").reshape(arr.shape)
    return q_arr, float(scale), int(zero_point)

def dequantize_int8(q_arr: NDArray, scale: float, zero_point: int = 0, dtype: str = "float32") -> NDArray:
    """
    Phase 166: Dequantizes an INT8 tensor back to floating-point representation:
    x = (q - zero_point) * scale
    """
    f = (q_arr.astype(dtype) - float(zero_point)) * float(scale)
    return f

def quantize_int4(arr: NDArray, block_size: int = 32) -> Tuple[NDArray, NDArray, NDArray]:
    """
    Phase 167: 4-Bit Packed Quantization Engine (INT4 / Q4_0 / Q4_1).
    Packs two 4-bit nibbles (range 0..15) per byte with block-wise scale and zero-point.
    Returns: (packed_weights, scales, zero_points)
    """
    def _flatten_all(lst):
        out = []
        for el in lst:
            if isinstance(el, list): out.extend(_flatten_all(el))
            else: out.append(float(el))
        return out
    flat_floats = _flatten_all(arr.tolist())
    n = len(flat_floats)
    if n % 2 != 0:
        flat_floats.append(0.0)
        n += 1
    
    packed_bytes = []
    scales = []
    zeros_list = []
    
    bs = int(block_size)
    for b_start in range(0, n, bs):
        b_end = _builtins.min(b_start + bs, n)
        block = flat_floats[b_start:b_end]
        min_v = _builtins.min(block)
        max_v = _builtins.max(block)
        scale = (max_v - min_v) / 15.0 if max_v > min_v else 1.0
        zp = min_v
        scales.append(scale)
        zeros_list.append(zp)
        
        q_nibbles = [_builtins.max(0, _builtins.min(15, int(_builtins.round((x - zp) / scale)))) for x in block]
        if len(q_nibbles) % 2 != 0:
            q_nibbles.append(0)
        for i in range(0, len(q_nibbles), 2):
            low = q_nibbles[i] & 0x0F
            high = (q_nibbles[i+1] & 0x0F) << 4
            packed_bytes.append(low | high)
            
    packed_arr = array(packed_bytes, dtype="uint8")
    scale_arr = array(scales, dtype="float32")
    zero_arr = array(zeros_list, dtype="float32")
    return packed_arr, scale_arr, zero_arr

def dequantize_int4(packed: NDArray, scales: NDArray, zeros: NDArray, original_shape: Tuple[int, ...], block_size: int = 32, dtype: str = "float32") -> NDArray:
    """
    Phase 167: Unpacks 4-bit nibbles and reconstructs full precision tensor:
    x = nibble * scale + zero_point
    """
    raw_bytes = bytes(memoryview(packed._handle))
    scale_list = scales.tolist() if isinstance(scales.tolist(), list) else [scales.tolist()]
    zero_list = zeros.tolist() if isinstance(zeros.tolist(), list) else [zeros.tolist()]
    
    total_elements = 1
    for s in original_shape: total_elements *= s
    
    floats = []
    block_idx = 0
    in_block = 0
    scale = scale_list[0] if scale_list else 1.0
    zp = zero_list[0] if zero_list else 0.0
    
    for byte in raw_bytes:
        low = byte & 0x0F
        high = (byte >> 4) & 0x0F
        for nib in (low, high):
            if len(floats) >= total_elements:
                break
            if in_block >= block_size:
                block_idx += 1
                in_block = 0
                scale = scale_list[block_idx] if block_idx < len(scale_list) else 1.0
                zp = zero_list[block_idx] if block_idx < len(zero_list) else 0.0
            floats.append(float(nib) * scale + zp)
            in_block += 1
            
    out_arr = array(floats[:total_elements], dtype=dtype).reshape(original_shape)
    return out_arr

def quantize_fp8(arr: NDArray, format: str = "e4m3") -> NDArray:
    """
    Phase 168: Block-Floating-Point Microscaling (FP8 E4M3 & E5M2) Formats.
    """
    target = "fp8_e4m3" if "4" in format else "fp8_e5m2"
    return arr.astype(target)

def dequantize_fp8(arr: NDArray, dtype: str = "float32") -> NDArray:
    """
    Phase 168: Upcasts FP8 array to Float32 or Float16.
    """
    return arr.astype(dtype)

def matmul_quantized(a: NDArray, q_weight: NDArray, scale: Any, zero_point: Any = 0, is_int4: bool = False, original_shape: Optional[Tuple[int, ...]] = None, block_size: int = 32) -> NDArray:
    """
    Phase 169 & 170: Fused / Dynamic Dequantize-MatMul Mixed Precision GEMM.
    Dequantizes weights dynamically on-the-fly and executes hardware matrix multiplication.
    """
    if is_int4:
        w_deq = dequantize_int4(q_weight, scale, zero_point, original_shape=original_shape, block_size=block_size, dtype=a.dtype)
    else:
        s = float(scale) if isinstance(scale, (int, float)) else float(scale.tolist()[0])
        zp = int(zero_point) if isinstance(zero_point, (int, float)) else int(zero_point.tolist()[0])
        w_deq = dequantize_int8(q_weight, scale=s, zero_point=zp, dtype=a.dtype)
    return a.matmul(w_deq)

from . import random
from . import fft

__all__ = [
    "NDArray",
    "ndarray",
    "array",
    "zeros",
    "ones",
    "empty",
    "full",
    "full_like",
    "asarray",
    "ascontiguousarray",
    "asfortranarray",
    "swapaxes",
    "save",
    "load",
    "reshape",
    "transpose",
    "broadcast_to",
    "broadcast_arrays",
    "add",
    "subtract",
    "multiply",
    "divide",
    "true_divide",
    "floor_divide",
    "remainder",
    "mod",
    "power",
    "negative",
    "absolute",
    "promote_types",
    "can_cast",
    "sin",
    "cos",
    "tan",
    "arcsin",
    "arccos",
    "arctan",
    "exp",
    "log",
    "log2",
    "log10",
    "sqrt",
    "sinh",
    "cosh",
    "tanh",
    "equal",
    "not_equal",
    "less",
    "less_equal",
    "greater",
    "greater_equal",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "invert",
    "bitwise_not",
    "left_shift",
    "right_shift",
    "where",
    "nonzero",
    "vectorize",
    "floor",
    "ceil",
    "trunc",
    "round_",
    "around",
    "clip",
    "copysign",
    "shares_memory",
    "may_share_memory",
    "sum",
    "prod",
    "amin",
    "amax",
    "min",
    "max",
    "mean",
    "cumsum",
    "outer",
    "matmul",
    "dot",
    "vdot",
    "inner",
    "trace",
    "einsum",
    "tensordot",
    "linalg",
    "float64",
    "float32",
    "float16",
    "bfloat16",
    "bf16",
    "fp8_e4m3",
    "fp8_e5m2",
    "int4",
    "int64",
    "int32",
    "int16",
    "int8",
    "uint64",
    "uint32",
    "uint16",
    "uint8",
    "bool_",
    "quantize_int8",
    "dequantize_int8",
    "quantize_int4",
    "dequantize_int4",
    "quantize_fp8",
    "dequantize_fp8",
    "matmul_quantized",
    "savez",
    "savez_compressed",
    "load_npz",
    "load",
    "save_safetensors",
    "load_safetensors",
    "distributed",
    "DeviceMesh",
    "DTensor",
    "Shard",
    "Replicate",
    "Partial",
    "distribute_tensor",
    "wasm",
    "memmap",
    "mmap_array",
    "save_h5",
    "load_h5",
    "save_zstd",
    "load_zstd",
    "to_arrow_tensor",
    "from_arrow_tensor",
    "save_parquet_tensors",
    "load_parquet_tensor",
    "create_shared_tensor_ring",
    "attach_shared_tensor_ring",
    "sparse",
    "vector",
    "jit",
    "compile",
]

from ..safetensors import save_safetensors, load_safetensors, savez, savez_compressed, load_npz
from ..storage.tensor_storage import (
    mmap_array,
    save_h5, load_h5, load_h5_slice, inspect_h5,
    save_zstd, load_zstd, inspect_zstd, compress_zstd_bytes, decompress_zstd_bytes,
    cloud_save_tensor, cloud_load_tensor, cloud_load_tensor_slice, cloud_inspect_tensor, cloud_tensor_stats, cloud_tensor_reset_stats,
    to_arrow_ipc, to_arrow_ipc_file, from_arrow_ipc, from_arrow_ipc_file, to_arrow_tensor, from_arrow_tensor,
    save_parquet_tensors, load_parquet_tensor, inspect_parquet_tensors,
    SharedTensorRingBuffer, create_shared_tensor_ring, attach_shared_tensor_ring
)
from .. import sparse
from .. import vector
from ..jit import compile, jit

memmap = mmap_array

def __getattr__(name: str) -> Any:
    if name == "distributed":
        from .. import distributed
        return distributed
    if name in ("DeviceMesh", "DTensor", "Shard", "Replicate", "Partial", "distribute_tensor"):
        from .. import distributed
        return getattr(distributed, name)
    if name == "wasm":
        from .. import wasm
        return wasm
    if name == "sparse":
        from .. import sparse
        return sparse
    if name == "nn":
        from .. import nn
        return nn
    if name == "vector":
        from .. import vector
        return vector
    if name == "jit":
        from .. import jit
        return jit
    if name == "compile":
        from ..jit import compile
        return compile
    if name == "multimodal":
        from .. import multimodal
        return multimodal
    if name == "mamba":
        from .. import mamba
        return mamba
    raise AttributeError(f"module 'openkl.numpy' has no attribute '{name}'")




