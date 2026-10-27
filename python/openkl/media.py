"""
OpenKL In-Engine Hardware-Accelerated Audio/Video Decoders (openkl.media).
Phase 315: Direct DMA decoding to N-D tensors bypassing intermediate NumPy/OpenCV copies.
"""

from typing import Optional, Any
import os

try:
    from . import _openkl
except (ImportError, ValueError):
    try:
        from .. import _openkl
    except ImportError:
        import _openkl

from .ndarray import NDArray
from .core.series import _parse_device

_NativeHardwareMediaDecoder = getattr(_openkl, "HardwareMediaDecoder", None)
VideoInfo = getattr(_openkl, "VideoInfo", None)
AudioInfo = getattr(_openkl, "AudioInfo", None)


def _parse_media_dtype(dtype: str) -> Any:
    dt = str(dtype).lower()
    if dt in ("float32", "f32", "float"):
        return _openkl.DataType.Float32
    elif dt in ("uint8", "u8", "byte"):
        return _openkl.DataType.UInt8
    elif dt in ("float16", "f16", "half"):
        return _openkl.DataType.Float16
    return _openkl.DataType.Float32


class HardwareMediaDecoder:
    """
    In-Engine Hardware-Accelerated Multimedia Decoder.
    Decodes video and audio streams directly into destination NDArray tensors.
    """

    @staticmethod
    def decode_video(
        filepath: str,
        max_frames: int = -1,
        target_width: int = -1,
        target_height: int = -1,
        dtype: str = "float32",
        device: str = "cpu",
    ) -> NDArray:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Video file not found: {filepath}")
        dt = _parse_media_dtype(dtype)
        dev = _parse_device(device)
        raw = _NativeHardwareMediaDecoder.decode_video(
            str(filepath), int(max_frames), int(target_width), int(target_height), dt, dev
        )
        return NDArray(raw)

    @staticmethod
    def get_video_info(filepath: str):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Video file not found: {filepath}")
        return _NativeHardwareMediaDecoder.get_video_info(str(filepath))

    @staticmethod
    def decode_audio(
        filepath: str,
        target_sample_rate: int = -1,
        target_channels: int = -1,
        dtype: str = "float32",
        device: str = "cpu",
    ) -> NDArray:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Audio file not found: {filepath}")
        dt = _parse_media_dtype(dtype)
        dev = _parse_device(device)
        raw = _NativeHardwareMediaDecoder.decode_audio(
            str(filepath), int(target_sample_rate), int(target_channels), dt, dev
        )
        return NDArray(raw)

    @staticmethod
    def get_audio_info(filepath: str):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Audio file not found: {filepath}")
        return _NativeHardwareMediaDecoder.get_audio_info(str(filepath))

    @staticmethod
    def is_hardware_video_acceleration_available() -> bool:
        return _NativeHardwareMediaDecoder.is_hardware_video_acceleration_available()

    @staticmethod
    def is_hardware_audio_acceleration_available() -> bool:
        return _NativeHardwareMediaDecoder.is_hardware_audio_acceleration_available()

    @staticmethod
    def get_hardware_backend_name() -> str:
        return _NativeHardwareMediaDecoder.get_hardware_backend_name()

    @staticmethod
    def save_synthetic_wav(
        filepath: str,
        sample_rate: int = 44100,
        duration_sec: float = 1.0,
        frequency_hz: float = 440.0,
    ) -> bool:
        return _NativeHardwareMediaDecoder.save_synthetic_wav(
            str(filepath), int(sample_rate), float(duration_sec), float(frequency_hz)
        )

    @staticmethod
    def save_synthetic_video(
        filepath: str,
        width: int = 128,
        height: int = 128,
        num_frames: int = 30,
        fps: float = 30.0,
    ) -> bool:
        return _NativeHardwareMediaDecoder.save_synthetic_video(
            str(filepath), int(width), int(height), int(num_frames), float(fps)
        )


def read_video(
    filepath: str,
    max_frames: int = -1,
    target_width: int = -1,
    target_height: int = -1,
    dtype: str = "float32",
    device: str = "cpu",
) -> NDArray:
    """
    Read video clip directly to 4D NDArray [Frames, Height, Width, Channels].
    """
    return HardwareMediaDecoder.decode_video(
        filepath, max_frames, target_width, target_height, dtype, device
    )


def read_audio(
    filepath: str,
    target_sample_rate: int = -1,
    target_channels: int = -1,
    dtype: str = "float32",
    device: str = "cpu",
) -> NDArray:
    """
    Read audio waveform directly to 1D/2D NDArray [Channels, Samples] or [Samples].
    """
    return HardwareMediaDecoder.decode_audio(
        filepath, target_sample_rate, target_channels, dtype, device
    )


def get_video_info(filepath: str):
    """
    Query video metadata (frame count, width, height, fps, duration).
    """
    return HardwareMediaDecoder.get_video_info(filepath)


def get_audio_info(filepath: str):
    """
    Query audio metadata (sample rate, channels, num samples, duration).
    """
    return HardwareMediaDecoder.get_audio_info(filepath)
