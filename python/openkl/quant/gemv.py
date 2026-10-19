"""
OpenKL Fused Low-Bit GEMV Micro-Kernels (INT4 / INT3 / INT2) (Track N, Phase 274).

Provides SIMD register-level on-the-fly unpacking and fused matrix-vector
multiplication for memory-bandwidth bound autoregressive token generation.
"""

from typing import Optional, Any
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


def pack_int4(int_tensor: Any) -> NDArray:
    """
    Pack an INT8/uint8 tensor of 4-bit integers [0..15] along the inner dimension.
    Two 4-bit values per byte: [M, K] -> [M, (K + 1) // 2].
    """
    h = _to_handle(int_tensor, "int8")
    return NDArray(_openkl.pack_int4(h))


def unpack_int4(packed_tensor: Any, original_k: int) -> NDArray:
    """
    Unpack packed 4-bit bytes back into INT8 values: [M, packed_k] -> [M, original_k].
    """
    h = _to_handle(packed_tensor, "uint8")
    return NDArray(_openkl.unpack_int4(h, int(original_k)))


def pack_int2(int_tensor: Any) -> NDArray:
    """
    Pack an INT8/uint8 tensor of 2-bit integers [0..3] along the inner dimension.
    Four 2-bit values per byte: [M, K] -> [M, (K + 3) // 4].
    """
    h = _to_handle(int_tensor, "int8")
    return NDArray(_openkl.pack_int2(h))


def unpack_int2(packed_tensor: Any, original_k: int) -> NDArray:
    """
    Unpack packed 2-bit bytes back into INT8 values: [M, packed_k] -> [M, original_k].
    """
    h = _to_handle(packed_tensor, "uint8")
    return NDArray(_openkl.unpack_int2(h, int(original_k)))


def pack_int3(int_tensor: Any) -> NDArray:
    """
    Pack an INT8/uint8 tensor of 3-bit integers [0..7] along the inner dimension.
    Eight 3-bit values across 3 bytes (24 bits): [M, K] -> [M, ceil(K * 3 / 8)].
    """
    h = _to_handle(int_tensor, "int8")
    return NDArray(_openkl.pack_int3(h))


def unpack_int3(packed_tensor: Any, original_k: int) -> NDArray:
    """
    Unpack packed 3-bit bytes back into INT8 values: [M, packed_k] -> [M, original_k].
    """
    h = _to_handle(packed_tensor, "uint8")
    return NDArray(_openkl.unpack_int3(h, int(original_k)))


def gemv_int4(x: Any, packed_w: Any, scales: Any, zeros: Optional[Any] = None,
              group_size: int = 128, bias: Optional[Any] = None) -> NDArray:
    """
    Fused INT4 GEMV kernel: y = x @ dequant(packed_w)^T + bias.
    
    Args:
        x: Input vector [K]
        packed_w: Packed INT4 weights [M, (K + 1) // 2]
        scales: Group scales [M, num_groups]
        zeros: Optional group zero-points [M, num_groups]
        group_size: Quantization group size (default: 128)
        bias: Optional bias vector [M]
        
    Returns:
        FP32 result vector [M]
    """
    h_x = _to_handle(x, "float32")
    h_w = _to_handle(packed_w, "uint8")
    h_s = _to_handle(scales, "float32")
    h_z = _to_handle(zeros, "float32") if zeros is not None else None
    h_b = _to_handle(bias, "float32") if bias is not None else None
    return NDArray(_openkl.gemv_int4(h_x, h_w, h_s, h_z, int(group_size), h_b))


def gemv_int3(x: Any, packed_w: Any, scales: Any, zeros: Optional[Any] = None,
              group_size: int = 128, bias: Optional[Any] = None) -> NDArray:
    """
    Fused INT3 GEMV kernel: y = x @ dequant(packed_w)^T + bias.
    """
    h_x = _to_handle(x, "float32")
    h_w = _to_handle(packed_w, "uint8")
    h_s = _to_handle(scales, "float32")
    h_z = _to_handle(zeros, "float32") if zeros is not None else None
    h_b = _to_handle(bias, "float32") if bias is not None else None
    return NDArray(_openkl.gemv_int3(h_x, h_w, h_s, h_z, int(group_size), h_b))


def gemv_int2(x: Any, packed_w: Any, scales: Any, zeros: Optional[Any] = None,
              group_size: int = 128, bias: Optional[Any] = None) -> NDArray:
    """
    Fused INT2 GEMV kernel: y = x @ dequant(packed_w)^T + bias.
    """
    h_x = _to_handle(x, "float32")
    h_w = _to_handle(packed_w, "uint8")
    h_s = _to_handle(scales, "float32")
    h_z = _to_handle(zeros, "float32") if zeros is not None else None
    h_b = _to_handle(bias, "float32") if bias is not None else None
    return NDArray(_openkl.gemv_int2(h_x, h_w, h_s, h_z, int(group_size), h_b))


def gemv_lowbit(x: Any, packed_w: Any, scales: Any, zeros: Optional[Any] = None,
                bits: int = 4, group_size: int = 128, bias: Optional[Any] = None) -> NDArray:
    """
    Generic low-bit GEMV dispatcher routing to INT4, INT3, or INT2 kernel based on `bits`.
    """
    h_x = _to_handle(x, "float32")
    h_w = _to_handle(packed_w, "uint8")
    h_s = _to_handle(scales, "float32")
    h_z = _to_handle(zeros, "float32") if zeros is not None else None
    h_b = _to_handle(bias, "float32") if bias is not None else None
    return NDArray(_openkl.gemv_lowbit(h_x, h_w, h_s, h_z, int(bits), int(group_size), h_b))
