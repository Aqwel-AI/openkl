import pytest
import numpy as np
import openkl as okl
import openkl.numpy as knp
from openkl.multimodal import (
    WindowType,
    PadMode,
    InterpolationMode,
    GridPadMode,
    ColorSpace,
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
    MultiModalBatch,
    TensorDataset,
    DataLoader
)


def test_phase_256_audio_windowing_and_stft_istft():
    win_len = 64
    hann = hann_window(win_len)
    hamming = hamming_window(win_len)
    blackman = blackman_window(win_len)
    bartlett = bartlett_window(win_len)
    kaiser = kaiser_window(win_len, beta=8.0)

    assert hann.shape == (win_len,)
    assert hamming.shape == (win_len,)
    assert blackman.shape == (win_len,)
    assert bartlett.shape == (win_len,)
    assert kaiser.shape == (win_len,)

    # Verify Hann window properties
    h_np = hann.to_numpy()
    assert np.isclose(h_np[0], 0.0, atol=1e-5)
    assert np.isclose(h_np[win_len // 2], 1.0, atol=1e-3)

    # Synthetic signal: 1024 samples
    N = 1024
    t = np.linspace(0, 1, N, endpoint=False)
    sig_np = np.sin(2 * np.pi * 5 * t) + 0.5 * np.cos(2 * np.pi * 20 * t)
    sig_arr = knp.array(sig_np, dtype="float32")

    n_fft = 256
    hop = 64
    stft_res = stft(sig_arr, n_fft=n_fft, hop_length=hop, win_length=n_fft, center=True)
    assert stft_res.ndim == 3
    assert stft_res.shape[1] == n_fft // 2 + 1
    assert stft_res.shape[2] == 2  # Real and Imag

    # Spectrograms
    mag = magnitude_spectrogram(stft_res)
    pwr = power_spectrogram(stft_res)
    assert mag.shape == (stft_res.shape[0], n_fft // 2 + 1)
    assert pwr.shape == (stft_res.shape[0], n_fft // 2 + 1)

    # Invertible reconstruction
    rec_sig = istft(stft_res, n_fft=n_fft, hop_length=hop, win_length=n_fft, center=True, target_length=N)
    assert rec_sig.shape == (N,)

    # Interior region error
    rec_np = rec_sig.to_numpy()
    err = np.max(np.abs(rec_np[n_fft : N - n_fft] - sig_np[n_fft : N - n_fft]))
    assert err < 0.15


def test_phase_257_mel_filterbank_and_mfcc():
    n_mels = 40
    n_fft = 256
    sr = 16000.0
    mel_basis = mel_filterbank(n_mels, n_fft, sample_rate=sr, f_min=0.0, f_max=8000.0, norm=True)
    assert mel_basis.shape == (n_mels, n_fft // 2 + 1)

    # Synthetic power spectrogram
    frames = 25
    pwr_spec = knp.ones((frames, n_fft // 2 + 1), dtype="float32")

    mel_spec = mel_spectrogram(pwr_spec, mel_basis)
    assert mel_spec.shape == (frames, n_mels)

    log_mel = log_mel_spectrogram(mel_spec)
    assert log_mel.shape == (frames, n_mels)

    mfcc_feats = mfcc(log_mel, n_mfcc=13)
    assert mfcc_feats.shape == (frames, 13)

    delta1 = compute_deltas(mfcc_feats, order=1, width=5)
    delta2 = compute_deltas(mfcc_feats, order=2, width=5)
    assert delta1.shape == (frames, 13)
    assert delta2.shape == (frames, 13)


def test_phase_258_spatial_transforms_and_grid_sample():
    # Affine grid for identity transform
    theta = knp.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype="float32")
    grid = affine_grid(theta, (1, 1, 8, 8), align_corners=True)
    assert grid.shape == (1, 8, 8, 2)

    # 4x4 test image
    img = knp.arange(16, dtype="float32").reshape((1, 1, 4, 4)) + 1.0

    # Grid sampling with bilinear, bicubic, nearest
    samp_bi = grid_sample(img, grid, mode="bilinear", pad_mode="border", align_corners=True)
    samp_cu = grid_sample(img, grid, mode="bicubic", pad_mode="border", align_corners=True)
    samp_nn = grid_sample(img, grid, mode="nearest", pad_mode="border", align_corners=True)

    assert samp_bi.shape == (1, 1, 8, 8)
    assert samp_cu.shape == (1, 1, 8, 8)
    assert samp_nn.shape == (1, 1, 8, 8)

    # High-level transforms
    resized = resize(img, (8, 8), mode="bilinear")
    assert resized.shape == (1, 1, 8, 8)

    rotated = rotate(img, 90.0, mode="bilinear")
    assert rotated.shape == (1, 1, 4, 4)

    translated = translate(img, 1.0, -1.0, mode="bilinear")
    assert translated.shape == (1, 1, 4, 4)

    scaled = scale(img, 2.0, 2.0, mode="bilinear")
    assert scaled.shape == (1, 1, 4, 4)


def test_phase_259_color_space_and_vision_transforms():
    # Create [1, 3, 2, 2] RGB image
    # Pixel 0: Red (1, 0, 0)
    # Pixel 1: Green (0, 1, 0)
    # Pixel 2: Blue (0, 0, 1)
    # Pixel 3: White (1, 1, 1)
    rgb_data = np.zeros((1, 3, 2, 2), dtype=np.float32)
    rgb_data[0, 0, 0, 0] = 1.0  # R
    rgb_data[0, 1, 0, 1] = 1.0  # G
    rgb_data[0, 2, 1, 0] = 1.0  # B
    rgb_data[0, :, 1, 1] = 1.0  # White
    rgb = knp.array(rgb_data, dtype="float32")

    # RGB to Grayscale
    gray = rgb_to_grayscale(rgb)
    assert gray.shape == (1, 1, 2, 2)
    g_np = gray.to_numpy()
    assert np.isclose(g_np[0, 0, 0, 0], 0.299, atol=1e-4)
    assert np.isclose(g_np[0, 0, 0, 1], 0.587, atol=1e-4)
    assert np.isclose(g_np[0, 0, 1, 0], 0.114, atol=1e-4)
    assert np.isclose(g_np[0, 0, 1, 1], 1.000, atol=1e-4)

    # Grayscale to RGB
    gray_rgb = grayscale_to_rgb(gray)
    assert gray_rgb.shape == (1, 3, 2, 2)

    # RGB <-> BGR
    bgr = rgb_to_bgr(rgb)
    rgb_back = bgr_to_rgb(bgr)
    assert np.allclose(rgb.to_numpy(), rgb_back.to_numpy(), atol=1e-5)

    # RGB <-> HSV
    hsv = rgb_to_hsv(rgb)
    assert hsv.shape == (1, 3, 2, 2)
    hsv_rgb = hsv_to_rgb(hsv)
    assert np.allclose(rgb.to_numpy(), hsv_rgb.to_numpy(), atol=1e-3)

    # Color jitter, normalize, flips, crops
    jittered = color_jitter(rgb, brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05)
    assert jittered.shape == rgb.shape

    normed = normalize(rgb, mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    assert normed.shape == rgb.shape

    hflip = horizontal_flip(rgb)
    vflip = vertical_flip(rgb)
    assert hflip.shape == rgb.shape
    assert vflip.shape == rgb.shape

    cropped = crop(rgb, top=0, left=0, height=1, width=1)
    assert cropped.shape == (1, 3, 1, 1)


def test_phase_260_multimodal_dataset_and_dataloader():
    num_samples = 15
    images = knp.ones((num_samples, 3, 16, 16), dtype="float32")
    audio = knp.zeros((num_samples, 256), dtype="float32")
    labels = knp.arange(num_samples, dtype="int64")

    dataset = TensorDataset({
        "image": images,
        "audio": audio,
        "label": labels
    })
    assert len(dataset) == num_samples

    # Single item access
    item0 = dataset[0]
    assert "image" in item0
    assert "audio" in item0
    assert "label" in item0
    assert item0["image"].shape == (3, 16, 16)
    assert item0["audio"].shape == (256,)
    assert item0["label"].shape == ()

    # DataLoader iteration
    batch_size = 4
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, prefetch_batches=2)
    assert len(loader) == 4  # ceil(15 / 4) = 4

    total_seen = 0
    batches_seen = 0
    for batch in loader:
        batches_seen += 1
        bs = batch["image"].shape[0]
        total_seen += bs
        assert batch["image"].shape == (bs, 3, 16, 16)
        assert batch["audio"].shape == (bs, 256)
        assert batch["label"].shape == (bs,)

    assert batches_seen == 4
    assert total_seen == num_samples
