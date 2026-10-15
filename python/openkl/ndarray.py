"""
OpenKL: Hardware-Accelerated N-Dimensional Array (NDArray).
100% written from scratch in C++20 with 64-byte aligned SIMD memory,
sub-microsecond strided slicing, and zero-copy Python Buffer Protocol.
"""

from typing import Tuple, List, Union, Optional, Any
import array as _py_array
try:
    from . import _openkl
except (ImportError, ValueError):
    try:
        from .. import _openkl
    except ImportError:
        import _openkl

def _wrap_operand(val: Any, target_dtype: str = "float64") -> 'NDArray':
    if isinstance(val, NDArray):
        return val
    if hasattr(val, "_handle"):
        return NDArray(val._handle)
    if hasattr(val, "__array_interface__") or isinstance(val, (bytes, bytearray, memoryview)):
        return NDArray.from_buffer(val, dtype=target_dtype, copy=False)
    if isinstance(val, (int, float, bool)):
        dt = target_dtype
        if dt.startswith("float"):
            buf = _py_array.array('d', [float(val)])
        elif dt.startswith("int") or dt.startswith("uint"):
            buf = _py_array.array('q', [int(val)])
        elif dt.startswith("bool"):
            buf = _py_array.array('B', [1 if val else 0])
        else:
            buf = _py_array.array('d', [float(val)])
        return NDArray.from_buffer(buf, dtype=dt, copy=True)
    from .numpy import array as _array
    return _array(val, dtype=target_dtype)

class NDArray:
    """
    OpenKL Hardware-Accelerated N-Dimensional Array.
    
    Backing storage is 64-byte aligned SIMD memory allocated via CPU posix_memalign,
    Apple Silicon Metal Unified Memory (UMA), or NVIDIA CUDA UVA.
    """
    def __init__(self, _handle: _openkl._NDArray):
        self._handle = _handle

    @classmethod
    def create(cls, shape: Union[int, Tuple[int, ...], List[int]], 
               dtype: str = "float64", 
               device: str = "cpu", 
               fortran_order: bool = False) -> 'NDArray':
        if isinstance(shape, int):
            shape = [shape]
        else:
            shape = list(shape)
        handle = _openkl.ndarray_create(shape, str(dtype).lower(), str(device).lower(), fortran_order)
        return cls(handle)

    @classmethod
    def zeros(cls, shape: Union[int, Tuple[int, ...], List[int]], 
              dtype: str = "float64", 
              device: str = "cpu") -> 'NDArray':
        if isinstance(shape, int):
            shape = [shape]
        else:
            shape = list(shape)
        handle = _openkl.ndarray_zeros(shape, str(dtype).lower(), str(device).lower())
        return cls(handle)

    @classmethod
    def ones(cls, shape: Union[int, Tuple[int, ...], List[int]], 
             dtype: str = "float64", 
             device: str = "cpu") -> 'NDArray':
        if isinstance(shape, int):
            shape = [shape]
        else:
            shape = list(shape)
        handle = _openkl.ndarray_ones(shape, str(dtype).lower(), str(device).lower())
        return cls(handle)

    @classmethod
    def from_buffer(cls, buffer_obj: Any, 
                    dtype: str = "", 
                    device: str = "cpu", 
                    copy: bool = False) -> 'NDArray':
        """
        Wrap any Python buffer-compatible object (NumPy array, memoryview, raw bytes)
        into an OpenKL NDArray with ZERO memory copy if copy=False.
        """
        handle = _openkl.ndarray_from_buffer(buffer_obj, str(dtype).lower(), str(device).lower(), copy)
        return cls(handle)

    @classmethod
    def from_column(cls, col: Any) -> 'NDArray':
        """
        Phase 109: OpenKL Column <-> NDArray Interop.
        Direct zero-copy conversion of an OpenKL Column buffer to an NDArray.
        """
        if hasattr(col, "_col"):
            raw_col = col._col
        else:
            raw_col = col
        handle = _openkl.ndarray_from_column(raw_col)
        return cls(handle)

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(self._handle.shape)

    @property
    def strides(self) -> Tuple[int, ...]:
        return tuple(self._handle.strides)

    @property
    def ndim(self) -> int:
        return self._handle.ndim

    @property
    def size(self) -> int:
        return self._handle.size

    @property
    def itemsize(self) -> int:
        return self._handle.itemsize

    @property
    def nbytes(self) -> int:
        return self._handle.nbytes

    @property
    def offset_bytes(self) -> int:
        return self._handle.offset_bytes

    @property
    def dtype(self) -> str:
        return self._handle.dtype_name

    @property
    def device(self) -> str:
        return self._handle.device_name

    @property
    def is_c_contiguous(self) -> bool:
        return self._handle.is_c_contiguous

    @property
    def is_f_contiguous(self) -> bool:
        return self._handle.is_f_contiguous

    def is_aligned(self, alignment: int = 64) -> bool:
        return self._handle.is_aligned(alignment)

    @property
    def data_ptr(self) -> int:
        return self._handle.data_ptr

    @property
    def has_base(self) -> bool:
        return self._handle.has_base

    @property
    def __array_interface__(self) -> dict:
        """
        Standard Python __array_interface__ protocol (Version 3).
        Allows zero-copy conversion into NumPy: np.asarray(openkl_arr).
        """
        return self._handle.__array_interface__

    def __dlpack__(self, stream: Any = None, max_version: Any = None, dl_device: Any = None, copy: Optional[bool] = None) -> Any:
        """
        Standard Python Array API DLPack protocol for zero-copy data exchange
        with PyTorch, JAX, CuPy, NumPy 2.x, and Polars.
        """
        return self._handle.__dlpack__(stream, max_version, dl_device, copy)

    def __dlpack_device__(self) -> Tuple[int, int]:
        """
        Standard Python Array API DLPack device inquiry protocol.
        Returns (device_type, device_id).
        """
        return self._handle.__dlpack_device__()

    @classmethod
    def from_dlpack(cls, obj: Any) -> 'NDArray':
        """
        Zero-copy ingestion of an array conforming to the Python DLPack data interchange standard.
        """
        handle = _openkl._NDArray.from_dlpack(obj)
        return cls(handle)

    def to_torch(self) -> Any:
        """Zero-copy export to PyTorch tensor via DLPack."""
        import torch
        return torch.from_dlpack(self)

    @classmethod
    def from_torch(cls, tensor: Any) -> 'NDArray':
        """Zero-copy import from PyTorch tensor via DLPack."""
        return cls.from_dlpack(tensor)

    def to_jax(self) -> Any:
        """Zero-copy export to JAX array via DLPack."""
        import jax.dlpack
        return jax.dlpack.from_dlpack(self)

    @classmethod
    def from_jax(cls, arr: Any) -> 'NDArray':
        """Zero-copy import from JAX array via DLPack."""
        return cls.from_dlpack(arr)

    def reshape(self, *shape: Any) -> 'NDArray':
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            resolved_shape = list(shape[0])
        else:
            resolved_shape = list(shape)
        new_handle = self._handle.reshape(resolved_shape)
        return NDArray(new_handle)

    def transpose(self, *axes: Any) -> 'NDArray':
        if len(axes) == 1 and isinstance(axes[0], (list, tuple)):
            perm = list(axes[0])
        else:
            perm = list(axes)
        new_handle = self._handle.transpose(perm)
        return NDArray(new_handle)

    @property
    def T(self) -> 'NDArray':
        return self.transpose()

    def ascontiguousarray(self) -> 'NDArray':
        return NDArray(self._handle.ascontiguousarray())

    def asfortranarray(self) -> 'NDArray':
        """
        Phase 107: Return an array (dimension >= 1) laid out in Fortran order in memory.
        """
        return NDArray(self._handle.asfortranarray())

    def swapaxes(self, axis1: int, axis2: int) -> 'NDArray':
        """
        Phase 107: Memory Order Transformations. Interchange two axes of an array.
        """
        return NDArray(self._handle.swapaxes(axis1, axis2))

    def __getitem__(self, key: Any) -> 'NDArray':
        """
        Phase 102 & 131 & 132: Strided Slicing, Fancy Indexing, and Boolean Masking.
        """
        if isinstance(key, NDArray):
            if key.dtype == "bool":
                return NDArray(self._handle.boolean_mask(key._handle))
            else:
                return NDArray(self._handle.take(key._handle, -1))
        if isinstance(key, (list, tuple)) and any(isinstance(k, NDArray) for k in key):
            arrs = [k._handle if isinstance(k, NDArray) else NDArray(k)._handle for k in key]
            return NDArray(self._handle.fancy_index(arrs))
        new_handle = self._handle._slice(key)
        return NDArray(new_handle)

    def __setitem__(self, key: Any, val: Any) -> None:
        """
        Phase 131 & 132: In-place scatter assignment and boolean masking mutation.
        """
        if isinstance(key, int):
            from .numpy import array as _knp_array
            idx_arr = _knp_array([key], dtype="int64")
            val_arr = _knp_array([val], dtype=self.dtype)
            self._handle.put(idx_arr._handle, val_arr._handle, -1)
            return
        if isinstance(key, NDArray):
            if key.dtype == "bool":
                if isinstance(val, (int, float, bool)):
                    self._handle.boolean_assign_scalar(key._handle, float(val))
                else:
                    vh = val._handle if isinstance(val, NDArray) else NDArray(val)._handle
                    self._handle.boolean_assign(key._handle, vh)
                return
            else:
                vh = val._handle if isinstance(val, NDArray) else NDArray(val)._handle
                self._handle.put(key._handle, vh, -1)
                return

    def __repr__(self) -> str:
        return f"openkl.ndarray(shape={list(self.shape)}, dtype='{self.dtype}', device='{self.device}')"

    def to_device(self, device: str) -> 'NDArray':
        """
        Phase 104 & 105: Unified Memory Architecture (UMA) Metal Pinning & CUDA UVA.
        """
        new_handle = self._handle.to_device(str(device).lower())
        return NDArray(new_handle)

    def astype(self, dtype: str, copy: bool = True, casting: str = "unsafe") -> 'NDArray':
        """
        Phase 106: Type Promotion & Automatic Casting.
        """
        new_handle = self._handle.astype(str(dtype).lower(), copy, casting)
        return NDArray(new_handle)

    def to_numpy(self):
        """
        Zero-copy bridge to NumPy array via Python buffer protocol.
        """
        import numpy as np
        if self.dtype == "bfloat16":
            try:
                import ml_dtypes
                return np.frombuffer(memoryview(self._handle), dtype=ml_dtypes.bfloat16).reshape(self.shape)
            except Exception:
                return np.array(self.tolist(), dtype=np.float32)
        elif self.dtype in ("fp8_e4m3", "fp8_e5m2"):
            return np.array(self.tolist(), dtype=np.float32)
        return np.asarray(self._handle)

    def tolist(self) -> Any:
        """
        Convert OpenKL NDArray to a nested Python list via Python buffer protocol.
        Zero dependency on NumPy.
        """
        if self.dtype == "bfloat16":
            import struct as _py_struct
            raw = bytes(memoryview(self._handle))
            count = len(raw) // 2
            uints = _py_struct.unpack(f"<{count}H", raw)
            floats = [_py_struct.unpack("<f", _py_struct.pack("<I", u << 16))[0] for u in uints]
            if len(self.shape) <= 1:
                return floats
            def _reshape(data, sh):
                if len(sh) == 1:
                    return data[:sh[0]]
                sub_size = 1
                for s in sh[1:]: sub_size *= s
                return [_reshape(data[i*sub_size:(i+1)*sub_size], sh[1:]) for i in range(sh[0])]
            return _reshape(floats, self.shape)
        elif self.dtype == "fp8_e4m3":
            import struct as _py_struct
            import math
            raw = bytes(memoryview(self._handle))
            floats = []
            for b in raw:
                sign = -1.0 if (b & 0x80) else 1.0
                exp = (b >> 3) & 0x0F
                mant = b & 0x07
                if (b & 0x7F) == 0:
                    floats.append(0.0 * sign)
                elif exp == 0:
                    floats.append(sign * (mant / 8.0) * math.ldexp(1.0, -6))
                else:
                    u = ((b & 0x80) << 24) | ((exp - 7 + 127) << 23) | (mant << 20)
                    floats.append(_py_struct.unpack("<f", _py_struct.pack("<I", u))[0])
            if len(self.shape) <= 1:
                return floats
            def _reshape(data, sh):
                if len(sh) == 1: return data[:sh[0]]
                sub_size = 1
                for s in sh[1:]: sub_size *= s
                return [_reshape(data[i*sub_size:(i+1)*sub_size], sh[1:]) for i in range(sh[0])]
            return _reshape(floats, self.shape)
        elif self.dtype == "fp8_e5m2":
            import struct as _py_struct
            import math
            raw = bytes(memoryview(self._handle))
            floats = []
            for b in raw:
                sign = -1.0 if (b & 0x80) else 1.0
                exp = (b >> 2) & 0x1F
                mant = b & 0x03
                if (b & 0x7F) == 0:
                    floats.append(0.0 * sign)
                elif exp == 0:
                    floats.append(sign * (mant / 4.0) * math.ldexp(1.0, -14))
                else:
                    u = ((b & 0x80) << 24) | ((exp - 15 + 127) << 23) | (mant << 21)
                    floats.append(_py_struct.unpack("<f", _py_struct.pack("<I", u))[0])
            if len(self.shape) <= 1:
                return floats
            def _reshape(data, sh):
                if len(sh) == 1: return data[:sh[0]]
                sub_size = 1
                for s in sh[1:]: sub_size *= s
                return [_reshape(data[i*sub_size:(i+1)*sub_size], sh[1:]) for i in range(sh[0])]
            return _reshape(floats, self.shape)
        return memoryview(self._handle).tolist()

    def broadcast_to(self, shape: Any) -> 'NDArray':
        """
        Phase 111: Broadcast array to a new shape with zero memory copy.
        """
        if isinstance(shape, int):
            shape = [shape]
        else:
            shape = list(shape)
        return NDArray(self._handle.broadcast_to(shape))

    # Phase 112–114: Operator Overloads
    def __add__(self, other: Any) -> 'NDArray':
        h = other._handle if isinstance(other, NDArray) else float(other)
        return NDArray(self._handle + h)

    def __radd__(self, other: Any) -> 'NDArray':
        return self.__add__(other)

    def __sub__(self, other: Any) -> 'NDArray':
        h = other._handle if isinstance(other, NDArray) else float(other)
        return NDArray(self._handle - h)

    def __rsub__(self, other: Any) -> 'NDArray':
        if isinstance(other, NDArray):
            return NDArray(other._handle - self._handle)
        return NDArray(self._handle.rsubtract_scalar(float(other)))

    def __mul__(self, other: Any) -> 'NDArray':
        h = other._handle if isinstance(other, NDArray) else float(other)
        return NDArray(self._handle * h)

    def __rmul__(self, other: Any) -> 'NDArray':
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> 'NDArray':
        h = other._handle if isinstance(other, NDArray) else float(other)
        return NDArray(self._handle / h)

    def __rtruediv__(self, other: Any) -> 'NDArray':
        if isinstance(other, NDArray):
            return NDArray(other._handle / self._handle)
        return NDArray(self._handle.rdivide_scalar(float(other)))

    def __floordiv__(self, other: Any) -> 'NDArray':
        h = other._handle if isinstance(other, NDArray) else float(other)
        return NDArray(self._handle // h)

    def __mod__(self, other: Any) -> 'NDArray':
        h = other._handle if isinstance(other, NDArray) else float(other)
        return NDArray(self._handle % h)

    def __pow__(self, other: Any) -> 'NDArray':
        h = other._handle if isinstance(other, NDArray) else float(other)
        return NDArray(self._handle ** h)

    def __rpow__(self, other: Any) -> 'NDArray':
        if isinstance(other, NDArray):
            return NDArray(other._handle ** self._handle)
        return NDArray(self._handle.rpower_scalar(float(other)))

    def __neg__(self) -> 'NDArray':
        return NDArray(-self._handle)

    def __abs__(self) -> 'NDArray':
        return NDArray(abs(self._handle))

    # Phase 116: Comparisons & Logical Operators
    def __eq__(self, other: Any) -> 'NDArray':
        h = other._handle if isinstance(other, NDArray) else float(other)
        return NDArray(self._handle == h)

    def __ne__(self, other: Any) -> 'NDArray':
        h = other._handle if isinstance(other, NDArray) else float(other)
        return NDArray(self._handle != h)

    def __lt__(self, other: Any) -> 'NDArray':
        h = other._handle if isinstance(other, NDArray) else float(other)
        return NDArray(self._handle < h)

    def __le__(self, other: Any) -> 'NDArray':
        h = other._handle if isinstance(other, NDArray) else float(other)
        return NDArray(self._handle <= h)

    def __gt__(self, other: Any) -> 'NDArray':
        h = other._handle if isinstance(other, NDArray) else float(other)
        return NDArray(self._handle > h)

    def __ge__(self, other: Any) -> 'NDArray':
        h = other._handle if isinstance(other, NDArray) else float(other)
        return NDArray(self._handle >= h)

    # Phase 116: Bitwise Operators
    def __and__(self, other: Any) -> 'NDArray':
        if not isinstance(other, NDArray):
            other = _wrap_operand(other, self.dtype)
        return NDArray(self._handle & other._handle)

    def __or__(self, other: Any) -> 'NDArray':
        if not isinstance(other, NDArray):
            other = _wrap_operand(other, self.dtype)
        return NDArray(self._handle | other._handle)

    def __xor__(self, other: Any) -> 'NDArray':
        if not isinstance(other, NDArray):
            other = _wrap_operand(other, self.dtype)
        return NDArray(self._handle ^ other._handle)

    def __invert__(self) -> 'NDArray':
        return NDArray(~self._handle)

    def __lshift__(self, other: Any) -> 'NDArray':
        if not isinstance(other, NDArray):
            other = _wrap_operand(other, self.dtype)
        return NDArray(self._handle << other._handle)

    def __rshift__(self, other: Any) -> 'NDArray':
        if not isinstance(other, NDArray):
            other = _wrap_operand(other, self.dtype)
        return NDArray(self._handle >> other._handle)

    # Phase 115: Transcendental Math
    def sin(self) -> 'NDArray': return NDArray(self._handle.sin())
    def cos(self) -> 'NDArray': return NDArray(self._handle.cos())
    def tan(self) -> 'NDArray': return NDArray(self._handle.tan())
    def arcsin(self) -> 'NDArray': return NDArray(self._handle.arcsin())
    def arccos(self) -> 'NDArray': return NDArray(self._handle.arccos())
    def arctan(self) -> 'NDArray': return NDArray(self._handle.arctan())
    def exp(self) -> 'NDArray': return NDArray(self._handle.exp())
    def log(self) -> 'NDArray': return NDArray(self._handle.log())
    def log2(self) -> 'NDArray': return NDArray(self._handle.log2())
    def log10(self) -> 'NDArray': return NDArray(self._handle.log10())
    def sqrt(self) -> 'NDArray': return NDArray(self._handle.sqrt())
    def sinh(self) -> 'NDArray': return NDArray(self._handle.sinh())
    def cosh(self) -> 'NDArray': return NDArray(self._handle.cosh())
    def tanh(self) -> 'NDArray': return NDArray(self._handle.tanh())

    # Phase 119: In-Place Arithmetic & Aliasing Detection
    def shares_memory_with(self, other: Any) -> bool:
        if not isinstance(other, NDArray):
            return False
        return self._handle.shares_memory_with(other._handle)

    def __iadd__(self, other: Any) -> 'NDArray':
        if not isinstance(other, NDArray):
            other = _wrap_operand(other, self.dtype)
        self._handle.add_inplace(other._handle)
        return self

    def __isub__(self, other: Any) -> 'NDArray':
        if not isinstance(other, NDArray):
            other = _wrap_operand(other, self.dtype)
        self._handle.subtract_inplace(other._handle)
        return self

    def __imul__(self, other: Any) -> 'NDArray':
        if not isinstance(other, NDArray):
            other = _wrap_operand(other, self.dtype)
        self._handle.multiply_inplace(other._handle)
        return self

    def __itruediv__(self, other: Any) -> 'NDArray':
        if not isinstance(other, NDArray):
            other = _wrap_operand(other, self.dtype)
        self._handle.divide_inplace(other._handle)
        return self

    # Phase 118: Rounding & Clipping
    def floor(self) -> 'NDArray': return NDArray(self._handle.floor())
    def ceil(self) -> 'NDArray': return NDArray(self._handle.ceil())
    def trunc(self) -> 'NDArray': return NDArray(self._handle.trunc())
    def round(self) -> 'NDArray': return NDArray(self._handle.round())
    def clip(self, a_min: float, a_max: float) -> 'NDArray':
        return NDArray(self._handle.clip(float(a_min), float(a_max)))
    def copysign(self, other: Any) -> 'NDArray':
        if not isinstance(other, NDArray):
            other = _wrap_operand(other, self.dtype)
        return NDArray(self._handle.copysign(other._handle))

    # Phase 120: Generalized Reductions
    def sum(self, axis: Any = None, keepdims: bool = False) -> 'NDArray':
        axes = [axis] if isinstance(axis, int) else (list(axis) if axis is not None else [])
        return NDArray(self._handle.sum(axes, keepdims))

    def prod(self, axis: Any = None, keepdims: bool = False) -> 'NDArray':
        axes = [axis] if isinstance(axis, int) else (list(axis) if axis is not None else [])
        return NDArray(self._handle.prod(axes, keepdims))

    def min(self, axis: Any = None, keepdims: bool = False) -> 'NDArray':
        axes = [axis] if isinstance(axis, int) else (list(axis) if axis is not None else [])
        return NDArray(self._handle.min(axes, keepdims))

    def max(self, axis: Any = None, keepdims: bool = False) -> 'NDArray':
        axes = [axis] if isinstance(axis, int) else (list(axis) if axis is not None else [])
        return NDArray(self._handle.max(axes, keepdims))

    def mean(self, axis: Any = None, keepdims: bool = False) -> 'NDArray':
        axes = [axis] if isinstance(axis, int) else (list(axis) if axis is not None else [])
        return NDArray(self._handle.mean(axes, keepdims))

    def cumsum(self, axis: Any = None) -> 'NDArray':
        if axis is None:
            return self.reshape([-1]).cumsum(0)
        return NDArray(self._handle.cumsum(axis))

    # Phase 121–122: Matrix Multiplication & Contractions
    def matmul(self, other: Any) -> 'NDArray':
        if not isinstance(other, NDArray):
            other = _wrap_operand(other, self.dtype)
        return NDArray(self._handle.matmul(other._handle))

    def __matmul__(self, other: Any) -> 'NDArray':
        return self.matmul(other)

    def __rmatmul__(self, other: Any) -> 'NDArray':
        if not isinstance(other, NDArray):
            other = _wrap_operand(other, self.dtype)
        return other.matmul(self)

    def dot(self, other: Any) -> 'NDArray':
        if not isinstance(other, NDArray):
            other = _wrap_operand(other, self.dtype)
        return NDArray(self._handle.dot(other._handle))

    def trace(self, offset: int = 0, axis1: int = 0, axis2: int = 1) -> 'NDArray':
        return NDArray(self._handle.trace(offset, axis1, axis2))

    # Track B: Hardware Tensor Cores & Co-Processing (Phases 171–180)
    def fma_gemm(self, other: Any) -> 'NDArray':
        if not isinstance(other, NDArray):
            other = _wrap_operand(other, self.dtype)
        return NDArray(self._handle.fma_gemm(other._handle))

    def morton_gemm(self, other: Any, leaf_threshold: int = 64) -> 'NDArray':
        if not isinstance(other, NDArray):
            other = _wrap_operand(other, self.dtype)
        return NDArray(self._handle.morton_gemm(other._handle, leaf_threshold))

    def tensordot(self, other: Any, axes: Any = 2) -> 'NDArray':
        if not isinstance(other, NDArray):
            other = _wrap_operand(other, self.dtype)
        if isinstance(axes, int):
            return NDArray(self._handle.tensordot(other._handle, axes))
        elif isinstance(axes, (tuple, list)) and len(axes) == 2:
            ax_a = list(axes[0]) if isinstance(axes[0], (list, tuple)) else [axes[0]]
            ax_b = list(axes[1]) if isinstance(axes[1], (list, tuple)) else [axes[1]]
            return NDArray(self._handle.tensordot(other._handle, ax_a, ax_b))
        else:
            raise ValueError("tensordot axes must be integer or pair of sequences")

    def matmul_act(self, other: Any, bias: Optional[Any] = None, activation: str = "identity", alpha: float = 0.01) -> 'NDArray':
        if not isinstance(other, NDArray):
            other = _wrap_operand(other, self.dtype)
        bias_h = bias._handle if isinstance(bias, NDArray) else (NDArray(bias)._handle if bias is not None else None)
        return NDArray(self._handle.matmul_act(other._handle, bias_h, activation, alpha))


    # Phase 131: Advanced Indexing (take, put)
    def take(self, indices: Any, axis: int = -1) -> 'NDArray':
        ih = indices._handle if isinstance(indices, NDArray) else NDArray(indices)._handle
        return NDArray(self._handle.take(ih, axis))

    def put(self, indices: Any, values: Any, axis: int = -1) -> None:
        ih = indices._handle if isinstance(indices, NDArray) else NDArray(indices)._handle
        vh = values._handle if isinstance(values, NDArray) else NDArray(values)._handle
        self._handle.put(ih, vh, axis)

    # Phase 133: Reductions (var, std)
    def var(self, axis: Any = None, ddof: int = 0, keepdims: bool = False) -> 'NDArray':
        axes = [axis] if isinstance(axis, int) else (list(axis) if axis is not None else [])
        return NDArray(self._handle.var(axes, ddof, keepdims))

    def std(self, axis: Any = None, ddof: int = 0, keepdims: bool = False) -> 'NDArray':
        axes = [axis] if isinstance(axis, int) else (list(axis) if axis is not None else [])
        return NDArray(self._handle.std(axes, ddof, keepdims))

    # Phase 134: Search & Extremum
    def argmin(self, axis: Any = None, keepdims: bool = False) -> 'NDArray':
        ax = -1 if axis is None else int(axis)
        return NDArray(self._handle.argmin(ax, keepdims))

    def argmax(self, axis: Any = None, keepdims: bool = False) -> 'NDArray':
        ax = -1 if axis is None else int(axis)
        return NDArray(self._handle.argmax(ax, keepdims))

    def nanmin(self, axis: Any = None, keepdims: bool = False) -> 'NDArray':
        axes = [axis] if isinstance(axis, int) else (list(axis) if axis is not None else [])
        return NDArray(self._handle.nanmin(axes, keepdims))

    def nanmax(self, axis: Any = None, keepdims: bool = False) -> 'NDArray':
        axes = [axis] if isinstance(axis, int) else (list(axis) if axis is not None else [])
        return NDArray(self._handle.nanmax(axes, keepdims))

    def nanargmin(self, axis: Any = None, keepdims: bool = False) -> 'NDArray':
        ax = -1 if axis is None else int(axis)
        return NDArray(self._handle.nanargmin(ax, keepdims))

    def nanargmax(self, axis: Any = None, keepdims: bool = False) -> 'NDArray':
        ax = -1 if axis is None else int(axis)
        return NDArray(self._handle.nanargmax(ax, keepdims))

    # Phase 135: Sorting
    def sort(self, axis: int = -1, kind: str = "quicksort") -> 'NDArray':
        return NDArray(self._handle.sort(axis, kind))

    def argsort(self, axis: int = -1, kind: str = "quicksort") -> 'NDArray':
        return NDArray(self._handle.argsort(axis, kind))

    # Phase 136: Quantiles
    def quantile(self, q: float, axis: Any = None, keepdims: bool = False) -> 'NDArray':
        axes = [axis] if isinstance(axis, int) else (list(axis) if axis is not None else [])
        return NDArray(self._handle.quantile(q, axes, keepdims))

    def percentile(self, q: float, axis: Any = None, keepdims: bool = False) -> 'NDArray':
        axes = [axis] if isinstance(axis, int) else (list(axis) if axis is not None else [])
        return NDArray(self._handle.percentile(q, axes, keepdims))

    def median(self, axis: Any = None, keepdims: bool = False) -> 'NDArray':
        axes = [axis] if isinstance(axis, int) else (list(axis) if axis is not None else [])
        return NDArray(self._handle.median(axes, keepdims))

    # Phase 137: Cumulative Reductions
    def cumprod(self, axis: Any = None) -> 'NDArray':
        ax = -1 if axis is None else int(axis)
        return NDArray(self._handle.cumprod(ax))

    def cummin(self, axis: Any = None) -> 'NDArray':
        ax = -1 if axis is None else int(axis)
        return NDArray(self._handle.cummin(ax))

    def cummax(self, axis: Any = None) -> 'NDArray':
        ax = -1 if axis is None else int(axis)
        return NDArray(self._handle.cummax(ax))

    # Phase 138: Flatten, Ravel, Squeeze, Expand Dims
    def ravel(self) -> 'NDArray':
        return NDArray(self._handle.ravel())

    def flatten(self) -> 'NDArray':
        return NDArray(self._handle.flatten())

    def squeeze(self, axis: Any = None) -> 'NDArray':
        axes = [axis] if isinstance(axis, int) else (list(axis) if axis is not None else [])
        return NDArray(self._handle.squeeze(axes))

    def expand_dims(self, axis: Any) -> 'NDArray':
        axes = [axis] if isinstance(axis, int) else list(axis)
        return NDArray(self._handle.expand_dims(axes))

    # Phase 140: Unique
    def unique(self, return_index: bool = False, return_inverse: bool = False, return_counts: bool = False) -> Any:
        u, idx, inv, cnt = self._handle.unique(return_index, return_inverse, return_counts)
        res = [NDArray(u)]
        if return_index: res.append(NDArray(idx))
        if return_inverse: res.append(NDArray(inv))
        if return_counts: res.append(NDArray(cnt))
        return tuple(res) if len(res) > 1 else res[0]

from_dlpack = NDArray.from_dlpack
