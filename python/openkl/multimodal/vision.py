"""
OpenKL Vision Tensor Pipeline (Phases 258–259).
Provides Spatial Transformations, 2D Grid Sampling (Bilinear, Bicubic, Nearest),
Vectorized Color Space Conversions (RGB, BGR, Grayscale, HSV),
Color Jitter, Normalization, Geometric Flips and Crops.
"""

from typing import Optional, Union, List, Tuple, Any
from ..ndarray import NDArray
try:
    from .. import _openkl
except ImportError:
    import _openkl

InterpolationMode = _openkl.InterpolationMode
GridPadMode = _openkl.GridPadMode
ColorSpace = _openkl.ColorSpace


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


def _parse_interp(mode: Union[str, _openkl.InterpolationMode]) -> _openkl.InterpolationMode:
    if isinstance(mode, _openkl.InterpolationMode):
        return mode
    m = str(mode).lower().replace("_", "")
    if m in ("bilinear", "linear"):
        return _openkl.InterpolationMode.Bilinear
    elif m in ("bicubic", "cubic"):
        return _openkl.InterpolationMode.Bicubic
    elif m in ("nearest", "near"):
        return _openkl.InterpolationMode.Nearest
    return _openkl.InterpolationMode.Bilinear


def _parse_grid_pad(pad: Union[str, _openkl.GridPadMode]) -> _openkl.GridPadMode:
    if isinstance(pad, _openkl.GridPadMode):
        return pad
    p = str(pad).lower().replace("_", "")
    if p in ("zeros", "zero", "constant"):
        return _openkl.GridPadMode.Zeros
    elif p in ("border", "clamp", "edge"):
        return _openkl.GridPadMode.Border
    elif p in ("reflection", "reflect"):
        return _openkl.GridPadMode.Reflection
    return _openkl.GridPadMode.Zeros


def _parse_colorspace(cs: Union[str, _openkl.ColorSpace]) -> _openkl.ColorSpace:
    if isinstance(cs, _openkl.ColorSpace):
        return cs
    c = str(cs).upper().replace("_", "")
    if c == "RGB":
        return _openkl.ColorSpace.RGB
    elif c == "BGR":
        return _openkl.ColorSpace.BGR
    elif c in ("GRAY", "GRAYSCALE"):
        return _openkl.ColorSpace.Grayscale
    elif c == "HSV":
        return _openkl.ColorSpace.HSV
    elif c in ("YCBCR", "YUV"):
        return _openkl.ColorSpace.YCbCr
    return _openkl.ColorSpace.RGB


# =========================================================================
# Phase 258: Spatial Transformations & Grid Sampling
# =========================================================================

def affine_grid(
    theta: Any,
    size: Union[List[int], Tuple[int, ...]],
    align_corners: bool = False
) -> NDArray:
    """
    Generate 2D sampling grid [N, H_out, W_out, 2] from affine transform matrices [N, 2, 3].
    """
    h_theta = _to_handle(theta, "float32")
    return NDArray(_openkl.affine_grid(h_theta, list(size), bool(align_corners)))


def grid_sample(
    input: Any,
    grid: Any,
    mode: Union[str, _openkl.InterpolationMode] = "bilinear",
    pad_mode: Union[str, _openkl.GridPadMode] = "zeros",
    align_corners: bool = False
) -> NDArray:
    """
    Sample input tensor [N, C, H_in, W_in] using sampling grid [N, H_out, W_out, 2].
    """
    h_in = _to_handle(input, "float32")
    h_grid = _to_handle(grid, "float32")
    m = _parse_interp(mode)
    pm = _parse_grid_pad(pad_mode)
    return NDArray(_openkl.grid_sample(h_in, h_grid, m, pm, bool(align_corners)))


def resize(
    input: Any,
    size: Union[int, Tuple[int, int], List[int]],
    mode: Union[str, _openkl.InterpolationMode] = "bilinear"
) -> NDArray:
    """
    Resize input image tensor [N, C, H, W] to target (out_h, out_w).
    """
    if isinstance(size, int):
        out_h = out_w = size
    else:
        out_h, out_w = size[0], size[1]
    h_in = _to_handle(input, "float32")
    m = _parse_interp(mode)
    return NDArray(_openkl.resize(h_in, int(out_h), int(out_w), m))


def rotate(
    input: Any,
    angle_degrees: float,
    mode: Union[str, _openkl.InterpolationMode] = "bilinear"
) -> NDArray:
    """
    Rotate input image tensor [N, C, H, W] around center by angle_degrees.
    """
    h_in = _to_handle(input, "float32")
    m = _parse_interp(mode)
    return NDArray(_openkl.rotate(h_in, float(angle_degrees), m))


def translate(
    input: Any,
    dx: float,
    dy: float,
    mode: Union[str, _openkl.InterpolationMode] = "bilinear"
) -> NDArray:
    """
    Translate input image tensor [N, C, H, W] by (dx, dy) pixels.
    """
    h_in = _to_handle(input, "float32")
    m = _parse_interp(mode)
    return NDArray(_openkl.translate(h_in, float(dx), float(dy), m))


def scale(
    input: Any,
    sx: float,
    sy: float,
    mode: Union[str, _openkl.InterpolationMode] = "bilinear"
) -> NDArray:
    """
    Scale input image tensor [N, C, H, W] by factors (sx, sy).
    """
    h_in = _to_handle(input, "float32")
    m = _parse_interp(mode)
    return NDArray(_openkl.scale(h_in, float(sx), float(sy), m))


# =========================================================================
# Phase 259: Color Space Conversions & Vision Augmentations
# =========================================================================

def convert_color(
    input: Any,
    src: Union[str, _openkl.ColorSpace],
    dst: Union[str, _openkl.ColorSpace]
) -> NDArray:
    """Convert tensor between color spaces (RGB, BGR, Grayscale, HSV, YCbCr)."""
    h_in = _to_handle(input, "float32")
    return NDArray(_openkl.convert_color(h_in, _parse_colorspace(src), _parse_colorspace(dst)))


def rgb_to_grayscale(input: Any) -> NDArray:
    """Convert RGB tensor [N, 3, H, W] to Grayscale [N, 1, H, W]."""
    h_in = _to_handle(input, "float32")
    return NDArray(_openkl.rgb_to_grayscale(h_in))


def grayscale_to_rgb(input: Any) -> NDArray:
    """Convert Grayscale tensor [N, 1, H, W] to RGB [N, 3, H, W]."""
    h_in = _to_handle(input, "float32")
    return NDArray(_openkl.grayscale_to_rgb(h_in))


def rgb_to_bgr(input: Any) -> NDArray:
    """Convert RGB tensor [N, 3, H, W] to BGR [N, 3, H, W]."""
    h_in = _to_handle(input, "float32")
    return NDArray(_openkl.rgb_to_bgr(h_in))


def bgr_to_rgb(input: Any) -> NDArray:
    """Convert BGR tensor [N, 3, H, W] to RGB [N, 3, H, W]."""
    h_in = _to_handle(input, "float32")
    return NDArray(_openkl.bgr_to_rgb(h_in))


def rgb_to_hsv(input: Any) -> NDArray:
    """Convert RGB tensor [N, 3, H, W] in [0, 1] to HSV [N, 3, H, W]."""
    h_in = _to_handle(input, "float32")
    return NDArray(_openkl.rgb_to_hsv(h_in))


def hsv_to_rgb(input: Any) -> NDArray:
    """Convert HSV tensor [N, 3, H, W] in [0, 1] to RGB [N, 3, H, W]."""
    h_in = _to_handle(input, "float32")
    return NDArray(_openkl.hsv_to_rgb(h_in))


def color_jitter(
    input: Any,
    brightness: float = 0.0,
    contrast: float = 0.0,
    saturation: float = 0.0,
    hue: float = 0.0
) -> NDArray:
    """
    Adjust brightness, contrast, saturation, and hue of an image tensor.
    """
    h_in = _to_handle(input, "float32")
    return NDArray(_openkl.color_jitter(
        h_in,
        float(brightness),
        float(contrast),
        float(saturation),
        float(hue)
    ))


def normalize(
    input: Any,
    mean: Union[List[float], Tuple[float, ...]],
    std: Union[List[float], Tuple[float, ...]]
) -> NDArray:
    """
    Normalize image tensor [N, C, H, W] with mean and std per channel.
    """
    h_in = _to_handle(input, "float32")
    return NDArray(_openkl.normalize(h_in, [float(m) for m in mean], [float(s) for s in std]))


def horizontal_flip(input: Any) -> NDArray:
    """Flip image horizontally along width axis."""
    h_in = _to_handle(input, "float32")
    return NDArray(_openkl.horizontal_flip(h_in))


def vertical_flip(input: Any) -> NDArray:
    """Flip image vertically along height axis."""
    h_in = _to_handle(input, "float32")
    return NDArray(_openkl.vertical_flip(h_in))


def crop(
    input: Any,
    top: int,
    left: int,
    height: int,
    width: int
) -> NDArray:
    """Crop image tensor [N, C, H, W] at [top:top+height, left:left+width]."""
    h_in = _to_handle(input, "float32")
    return NDArray(_openkl.crop(h_in, int(top), int(left), int(height), int(width)))
