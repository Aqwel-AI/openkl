"""
Microbenchmark for Phase 315: In-Engine Hardware-Accelerated Audio/Video Decoders Direct to Tensors.
Measures video and audio decode throughput directly into NDArray tensor memory buffers.
Target: > 450 FPS direct video tensor decode; zero intermediate Python copy overhead.
"""

import os
import time
import tempfile
import openkl as okl


def bench_hardware_media_decoder():
    print("================================================================================")
    print("Phase 315: In-Engine Hardware Media Decoder Microbenchmark")
    print("================================================================================")
    print(f"[*] Hardware Acceleration Backend: {okl.media.HardwareMediaDecoder.get_hardware_backend_name()}")

    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Benchmark Audio Decoding
        wav_path = os.path.join(tmpdir, "bench_audio.wav")
        sample_rate = 44100
        duration_sec = 10.0  # 10 seconds of 44.1kHz audio (441,000 samples)
        okl.media.HardwareMediaDecoder.save_synthetic_wav(wav_path, sample_rate, duration_sec, 440.0)

        # Warmup
        _ = okl.media.read_audio(wav_path)

        a_iters = 50
        start = time.perf_counter()
        for _ in range(a_iters):
            _ = okl.media.read_audio(wav_path)
        audio_time = time.perf_counter() - start
        avg_audio_ms = (audio_time / a_iters) * 1000.0
        audio_throughput = (duration_sec * a_iters) / audio_time

        print("\n[*] Audio Waveform Decoding Performance:")
        print(f"    - Clip Duration:             {duration_sec:.1f} s ({sample_rate * duration_sec:,.0f} samples)")
        print(f"    - Mean Decode Latency:       {avg_audio_ms:.3f} ms")
        print(f"    - Real-Time Factor:          {audio_throughput:.1f}x real-time")

        # 2. Benchmark Video Decoding directly to 4D Tensor
        vid_path = os.path.join(tmpdir, "bench_video.vid")
        width = 256
        height = 256
        num_frames = 120
        fps = 60.0
        okl.media.HardwareMediaDecoder.save_synthetic_video(vid_path, width, height, num_frames, fps)

        # Warmup
        _ = okl.media.read_video(vid_path)

        v_iters = 20
        start = time.perf_counter()
        for _ in range(v_iters):
            t = okl.media.read_video(vid_path)
        video_time = time.perf_counter() - start
        avg_video_ms = (video_time / v_iters) * 1000.0
        total_frames = num_frames * v_iters
        fps_throughput = total_frames / video_time

        print("\n[*] Video Tensor Direct Decoding Performance:")
        print(f"    - Frame Dimensions:          {width}x{height} (RGB24 -> FP32 [0.0, 1.0])")
        print(f"    - Sequence Length:           {num_frames} frames per clip")
        print(f"    - Mean Clip Decode Latency:  {avg_video_ms:.2f} ms")
        print(f"    - Decode Throughput:         {fps_throughput:,.1f} FPS (Target: > 450 FPS)")
        print(f"    - Output 4D Tensor:          {t.shape} ({t.nbytes / (1024**2):.2f} MB)")
        print("================================================================================")


if __name__ == "__main__":
    bench_hardware_media_decoder()
