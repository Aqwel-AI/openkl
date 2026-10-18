#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include "openkl/compute/ndarray.hpp"

namespace openkl {
namespace multimodal {

enum class WindowType {
    Hann = 0,
    Hamming,
    Blackman,
    Bartlett,
    Kaiser
};

enum class PadMode {
    Reflect = 0,
    Constant,
    Replicate
};

// Phase 256: Windowing Functions
std::shared_ptr<NDArray> hann_window(int64_t window_length, bool periodic = true);
std::shared_ptr<NDArray> hamming_window(int64_t window_length, bool periodic = true);
std::shared_ptr<NDArray> blackman_window(int64_t window_length, bool periodic = true);
std::shared_ptr<NDArray> bartlett_window(int64_t window_length);
std::shared_ptr<NDArray> kaiser_window(int64_t window_length, double beta = 12.0);

// Phase 256: Short-Time Fourier Transform (STFT) & Inverse STFT (ISTFT)
// Returns [frames, n_fft / 2 + 1, 2] representing (real, imag)
std::shared_ptr<NDArray> stft(const NDArray& signal,
                              int64_t n_fft = 512,
                              int64_t hop_length = 128,
                              int64_t win_length = -1,
                              const NDArray* window = nullptr,
                              bool center = true,
                              PadMode pad_mode = PadMode::Reflect,
                              bool normalized = false,
                              bool onesided = true);

// Reconstructs time-domain 1D signal from complex STFT tensor [frames, n_fft / 2 + 1, 2]
std::shared_ptr<NDArray> istft(const NDArray& stft_tensor,
                               int64_t n_fft = 512,
                               int64_t hop_length = 128,
                               int64_t win_length = -1,
                               const NDArray* window = nullptr,
                               bool center = true,
                               bool normalized = false,
                               bool onesided = true,
                               int64_t target_length = -1);

// Computes magnitude spectrogram sqrt(real^2 + imag^2) -> shape [frames, n_fft / 2 + 1]
std::shared_ptr<NDArray> magnitude_spectrogram(const NDArray& stft_tensor);

// Computes power spectrogram (real^2 + imag^2) -> shape [frames, n_fft / 2 + 1]
std::shared_ptr<NDArray> power_spectrogram(const NDArray& stft_tensor);

// Phase 257: Mel-Scale Filterbanks & MFCC Feature Extractor
// Generates [n_mels, n_fft / 2 + 1] triangular filterbank matrix
std::shared_ptr<NDArray> mel_filterbank(int64_t n_mels,
                                        int64_t n_fft,
                                        double sample_rate = 16000.0,
                                        double f_min = 0.0,
                                        double f_max = -1.0,
                                        bool norm = true);

// Maps STFT spectrogram [frames, freq_bins] to Mel spectrogram [frames, n_mels]
std::shared_ptr<NDArray> mel_spectrogram(const NDArray& spectrogram,
                                         const NDArray& mel_basis);

// Computes Log-Mel spectrogram: log(max(eps, mel_spec))
std::shared_ptr<NDArray> log_mel_spectrogram(const NDArray& mel_spec,
                                             double eps = 1e-6);

// Computes Mel-Frequency Cepstral Coefficients (MFCC) via DCT-II over Log-Mel spectrogram
std::shared_ptr<NDArray> mfcc(const NDArray& log_mel_spec,
                              int64_t n_mfcc = 13);

// Computes Delta / Delta-Delta (velocity / acceleration) coefficients along time axis
std::shared_ptr<NDArray> compute_deltas(const NDArray& features,
                                        int64_t order = 1,
                                        int64_t width = 5);

} // namespace multimodal
} // namespace openkl
