"""
OpenKL Multi-Modal Vision & Audio Tensor Pipeline .

Provides end-to-end tensor transformations for vision and audio:
- Windowing (Hann, Hamming, Blackman, Bartlett, Kaiser), STFT, ISTFT, Spectrograms
- Mel-Scale Filterbanks, Log-Mel Spectrograms, MFCC Features & Deltas
- Spatial Transformations, affine_grid, grid_sample, resize, rotate, translate, scale
- Vectorized Color Conversions (RGB, BGR, Grayscale, HSV), Color Jitter, Normalize, Flips, Crops
- Multi-Modal Dataset, TensorDataset, and Prefetching DataLoader
"""

from .audio import (
    WindowType,
    PadMode,
    hann_window,
    hamming_window,
    blackman_window,
    bartlett_window,
    kaiser_window,
    stft,
    istft,
    magnitude_spectrogram,
    power_spectrogram,
    mel_filterbank,
    mel_spectrogram,
    log_mel_spectrogram,
    mfcc,
    compute_deltas,
)

from .vision import (
    InterpolationMode,
    GridPadMode,
    ColorSpace,
    affine_grid,
    grid_sample,
    resize,
    rotate,
    translate,
    scale,
    convert_color,
    rgb_to_grayscale,
    grayscale_to_rgb,
    rgb_to_bgr,
    bgr_to_rgb,
    rgb_to_hsv,
    hsv_to_rgb,
    color_jitter,
    normalize,
    horizontal_flip,
    vertical_flip,
    crop,
)

from .data import (
    MultiModalBatch,
    Dataset,
    TensorDataset,
    DataLoader,
)

__all__ = [
    # Audio
    "WindowType",
    "PadMode",
    "hann_window",
    "hamming_window",
    "blackman_window",
    "bartlett_window",
    "kaiser_window",
    "stft",
    "istft",
    "magnitude_spectrogram",
    "power_spectrogram",
    "mel_filterbank",
    "mel_spectrogram",
    "log_mel_spectrogram",
    "mfcc",
    "compute_deltas",
    # Vision
    "InterpolationMode",
    "GridPadMode",
    "ColorSpace",
    "affine_grid",
    "grid_sample",
    "resize",
    "rotate",
    "translate",
    "scale",
    "convert_color",
    "rgb_to_grayscale",
    "grayscale_to_rgb",
    "rgb_to_bgr",
    "bgr_to_rgb",
    "rgb_to_hsv",
    "hsv_to_rgb",
    "color_jitter",
    "normalize",
    "horizontal_flip",
    "vertical_flip",
    "crop",
    # Data
    "MultiModalBatch",
    "Dataset",
    "TensorDataset",
    "DataLoader",
]
