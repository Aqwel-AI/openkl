"""
OpenKL Audio Tensor Pipeline (Phases 256–257).
Provides Short-Time Fourier Transform (STFT), Inverse STFT (ISTFT),
Audio Windowing Functions, Mel-Scale Filterbanks, Log-Mel Spectrograms,
and Mel-Frequency Cepstral Coefficients (MFCC).
"""

from typing import Optional, Union, Any
from ..ndarray import NDArray
try:
    from .. import _openkl
except ImportError:
    import _openkl

WindowType = _openkl.WindowType
PadMode = _openkl.PadMode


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


def _parse_pad_mode(mode: Union[str, _openkl.PadMode]) -> _openkl.PadMode:
    if isinstance(mode, _openkl.PadMode):
        return mode
    m = str(mode).lower().replace("_", "")
    if m in ("reflect", "reflection"):
        return _openkl.PadMode.Reflect
    elif m in ("constant", "zero", "zeros"):
        return _openkl.PadMode.Constant
    elif m in ("replicate", "edge", "clamp"):
        return _openkl.PadMode.Replicate
    return _openkl.PadMode.Reflect


# =========================================================================
# Phase 256: Windowing Functions & STFT / ISTFT
# =========================================================================

def hann_window(window_length: int, periodic: bool = True) -> NDArray:
    """Generate a Hann (Hanning) window of length window_length."""
    return NDArray(_openkl.hann_window(int(window_length), bool(periodic)))


def hamming_window(window_length: int, periodic: bool = True) -> NDArray:
    """Generate a Hamming window of length window_length."""
    return NDArray(_openkl.hamming_window(int(window_length), bool(periodic)))


def blackman_window(window_length: int, periodic: bool = True) -> NDArray:
    """Generate a Blackman window of length window_length."""
    return NDArray(_openkl.blackman_window(int(window_length), bool(periodic)))


def bartlett_window(window_length: int) -> NDArray:
    """Generate a Bartlett (triangular) window of length window_length."""
    return NDArray(_openkl.bartlett_window(int(window_length)))


def kaiser_window(window_length: int, beta: float = 12.0) -> NDArray:
    """Generate a Kaiser window with shape parameter beta."""
    return NDArray(_openkl.kaiser_window(int(window_length), float(beta)))


def stft(
    signal: Any,
    n_fft: int = 512,
    hop_length: int = 128,
    win_length: Optional[int] = None,
    window: Optional[Any] = None,
    center: bool = True,
    pad_mode: Union[str, _openkl.PadMode] = "reflect",
    normalized: bool = False,
    onesided: bool = True
) -> NDArray:
    """
    Compute Short-Time Fourier Transform (STFT) of 1D signal.
    Returns complex tensor of shape [frames, n_fft // 2 + 1, 2] (or [frames, n_fft, 2] if onesided=False).
    """
    h_sig = _to_handle(signal, "float32")
    w_len = int(win_length) if win_length is not None else -1
    h_win = _to_handle(window, "float32") if window is not None else None
    pm = _parse_pad_mode(pad_mode)
    res = _openkl.stft(
        h_sig,
        int(n_fft),
        int(hop_length),
        w_len,
        h_win,
        bool(center),
        pm,
        bool(normalized),
        bool(onesided)
    )
    return NDArray(res)


def istft(
    stft_tensor: Any,
    n_fft: int = 512,
    hop_length: int = 128,
    win_length: Optional[int] = None,
    window: Optional[Any] = None,
    center: bool = True,
    normalized: bool = False,
    onesided: bool = True,
    target_length: int = -1
) -> NDArray:
    """
    Reconstruct 1D time-domain audio signal from complex STFT tensor via overlap-add synthesis.
    """
    h_stft = _to_handle(stft_tensor, "float32")
    w_len = int(win_length) if win_length is not None else -1
    h_win = _to_handle(window, "float32") if window is not None else None
    res = _openkl.istft(
        h_stft,
        int(n_fft),
        int(hop_length),
        w_len,
        h_win,
        bool(center),
        bool(normalized),
        bool(onesided),
        int(target_length)
    )
    return NDArray(res)


def magnitude_spectrogram(stft_tensor: Any) -> NDArray:
    """Compute magnitude spectrogram sqrt(real^2 + imag^2)."""
    h_stft = _to_handle(stft_tensor, "float32")
    return NDArray(_openkl.magnitude_spectrogram(h_stft))


def power_spectrogram(stft_tensor: Any) -> NDArray:
    """Compute power spectrogram (real^2 + imag^2)."""
    h_stft = _to_handle(stft_tensor, "float32")
    return NDArray(_openkl.power_spectrogram(h_stft))


# =========================================================================
# Phase 257: Mel-Scale Filterbanks, Log-Mel & MFCC Features
# =========================================================================

def mel_filterbank(
    n_mels: int,
    n_fft: int,
    sample_rate: float = 16000.0,
    f_min: float = 0.0,
    f_max: float = -1.0,
    norm: bool = True
) -> NDArray:
    """
    Generate triangular Mel-scale filterbank matrix of shape [n_mels, n_fft // 2 + 1].
    """
    return NDArray(_openkl.mel_filterbank(
        int(n_mels),
        int(n_fft),
        float(sample_rate),
        float(f_min),
        float(f_max),
        bool(norm)
    ))


def mel_spectrogram(spectrogram: Any, mel_basis: Any) -> NDArray:
    """
    Map linear STFT spectrogram [frames, freq_bins] to Mel scale [frames, n_mels].
    """
    h_spec = _to_handle(spectrogram, "float32")
    h_mel = _to_handle(mel_basis, "float32")
    return NDArray(_openkl.mel_spectrogram(h_spec, h_mel))


def log_mel_spectrogram(mel_spec: Any, eps: float = 1e-6) -> NDArray:
    """
    Compute Log-Mel spectrogram: log(max(eps, mel_spec)).
    """
    h_mel = _to_handle(mel_spec, "float32")
    return NDArray(_openkl.log_mel_spectrogram(h_mel, float(eps)))


def mfcc(log_mel_spec: Any, n_mfcc: int = 13) -> NDArray:
    """
    Compute Mel-Frequency Cepstral Coefficients (MFCC) via DCT-II over Log-Mel spectrogram.
    """
    h_lms = _to_handle(log_mel_spec, "float32")
    return NDArray(_openkl.mfcc(h_lms, int(n_mfcc)))


def compute_deltas(features: Any, order: int = 1, width: int = 5) -> NDArray:
    """
    Compute temporal velocity (order=1) or acceleration (order=2) deltas along time axis.
    """
    h_feat = _to_handle(features, "float32")
    return NDArray(_openkl.compute_deltas(h_feat, int(order), int(width)))
