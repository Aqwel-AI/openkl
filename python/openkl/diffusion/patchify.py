"""
OpenKL Tensor Patchification & De-Patchification (Track M, Phase 269).

Provides 2D image and 3D spatio-temporal video tubelet decomposition,
exact inverse reconstruction (unpatchify), and linear patch embedding projections.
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


def patchify_2d(
    input: Any,
    patch_h: int,
    patch_w: int,
    channels_first: bool = True
) -> NDArray:
    """
    Decomposes 2D image tensors into flattened patch tokens:
    [B, C, H, W] -> [B, N, C * patch_h * patch_w] where N = (H / patch_h) * (W / patch_w).
    """
    hi = _to_handle(input, "float32")
    return NDArray(_openkl.patchify_2d(hi, int(patch_h), int(patch_w), bool(channels_first)))


def unpatchify_2d(
    patches: Any,
    H: int,
    W: int,
    patch_h: int,
    patch_w: int,
    C: int,
    channels_first: bool = True
) -> NDArray:
    """
    Exact inverse reconstruction of 2D images from patch tokens:
    [B, N, C * patch_h * patch_w] -> [B, C, H, W].
    """
    hp = _to_handle(patches, "float32")
    return NDArray(_openkl.unpatchify_2d(
        hp, int(H), int(W), int(patch_h), int(patch_w), int(C), bool(channels_first)
    ))


def patchify_3d(
    input: Any,
    pt: int,
    ph: int,
    pw: int,
    channels_first: bool = True
) -> NDArray:
    """
    Decomposes 3D spatio-temporal video tensors into tubelet tokens:
    [B, C, T, H, W] -> [B, N, C * pt * ph * pw] where N = (T / pt) * (H / ph) * (W / pw).
    """
    hi = _to_handle(input, "float32")
    return NDArray(_openkl.patchify_3d(hi, int(pt), int(ph), int(pw), bool(channels_first)))


def unpatchify_3d(
    patches: Any,
    T: int,
    H: int,
    W: int,
    pt: int,
    ph: int,
    pw: int,
    C: int,
    channels_first: bool = True
) -> NDArray:
    """
    Exact inverse reconstruction of 3D videos from tubelet tokens:
    [B, N, C * pt * ph * pw] -> [B, C, T, H, W].
    """
    hp = _to_handle(patches, "float32")
    return NDArray(_openkl.unpatchify_3d(
        hp, int(T), int(H), int(W), int(pt), int(ph), int(pw), int(C), bool(channels_first)
    ))


def patch_embed(
    input: Any,
    weight: Any,
    bias: Optional[Any] = None,
    patch_h: int = 2,
    patch_w: int = 2,
    pos_embed: Optional[Any] = None,
    channels_first: bool = True
) -> NDArray:
    """
    Patch embedding projection kernel:
    1. patches = patchify_2d(input, patch_h, patch_w)  # [B, N, D_patch]
    2. tokens = patches @ weight.T + bias               # [B, N, D_model]
    3. tokens += pos_embed (if provided)
    """
    hi = _to_handle(input, "float32")
    hw = _to_handle(weight, "float32")
    hb = _to_handle(bias, "float32") if bias is not None else None
    hpe = _to_handle(pos_embed, "float32") if pos_embed is not None else None
    return NDArray(_openkl.patch_embed(
        hi, hw, hb, int(patch_h), int(patch_w), hpe, bool(channels_first)
    ))
