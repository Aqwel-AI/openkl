"""
Unit and integration test suite for Phase 315:
In-Engine Hardware-Accelerated Audio/Video Decoders Direct to Tensors.
"""

import os
import tempfile
import pytest
import numpy as np
import openkl as okl


class TestPhase315HardwareMediaDecoder:

    @pytest.fixture(autouse=True)
    def setup_tmpdir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self.tmpdir = tmpdir
            yield

    def test_synthetic_wav_and_direct_audio_tensor_decoding(self):
        wav_path = os.path.join(self.tmpdir, "test_audio.wav")
        sample_rate = 44100
        duration_sec = 0.5
        freq = 440.0

        # 1. Synthesize verified WAV file
        ok = okl.media.HardwareMediaDecoder.save_synthetic_wav(
            wav_path, sample_rate=sample_rate, duration_sec=duration_sec, frequency_hz=freq
        )
        assert ok
        assert os.path.exists(wav_path)

        # 2. Query audio info
        info = okl.media.get_audio_info(wav_path)
        assert info.sample_rate == sample_rate
        assert info.channels == 1
        assert info.num_samples == int(sample_rate * duration_sec)
        assert abs(info.duration_sec - duration_sec) < 1e-3

        # 3. Direct decode to 1D Tensor
        audio_tensor = okl.media.read_audio(wav_path, dtype="float32")
        assert isinstance(audio_tensor, okl.NDArray)
        assert audio_tensor.ndim == 1
        assert audio_tensor.shape == (info.num_samples,)

        # Check values in normalized range [-1.0, 1.0]
        arr = np.array(audio_tensor)
        assert np.max(arr) <= 1.0
        assert np.min(arr) >= -1.0
        assert np.max(arr) > 0.8  # Sinusoidal peak near 1.0

    def test_synthetic_video_and_direct_4d_tensor_decoding(self):
        vid_path = os.path.join(self.tmpdir, "test_video.vid")
        width = 64
        height = 64
        num_frames = 15
        fps = 30.0

        # 1. Synthesize verified raw video container
        ok = okl.media.HardwareMediaDecoder.save_synthetic_video(
            vid_path, width=width, height=height, num_frames=num_frames, fps=fps
        )
        assert ok
        assert os.path.exists(vid_path)

        # 2. Query video info
        info = okl.media.get_video_info(vid_path)
        assert info.width == width
        assert info.height == height
        assert info.num_frames == num_frames
        assert info.fps == fps
        assert abs(info.duration_sec - (num_frames / fps)) < 1e-3

        # 3. Direct decode to 4D Tensor: [Frames, Height, Width, Channels]
        video_tensor = okl.media.read_video(vid_path, dtype="float32")
        assert isinstance(video_tensor, okl.NDArray)
        assert video_tensor.ndim == 4
        assert video_tensor.shape == (num_frames, height, width, 3)

        arr = np.array(video_tensor)
        assert np.max(arr) <= 1.0
        assert np.min(arr) >= 0.0

        # 4. Test max_frames truncation
        truncated = okl.media.read_video(vid_path, max_frames=5)
        assert truncated.shape == (5, height, width, 3)

        # 5. Test spatial downsampling directly in decoder
        resized = okl.media.read_video(vid_path, target_width=32, target_height=32)
        assert resized.shape == (num_frames, 32, 32, 3)

    def test_hardware_telemetry_and_error_handling(self):
        backend = okl.media.HardwareMediaDecoder.get_hardware_backend_name()
        assert len(backend) > 0
        print(f"[*] Hardware Media Acceleration Backend: {backend}")

        # Non-existent file error
        with pytest.raises(FileNotFoundError):
            okl.media.read_video("/nonexistent/video.mp4")

        with pytest.raises(FileNotFoundError):
            okl.media.read_audio("/nonexistent/audio.wav")
