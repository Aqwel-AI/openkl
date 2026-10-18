#include "openkl/multimodal/audio.hpp"
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <numbers>

namespace openkl {
namespace multimodal {

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Zeroth-order modified Bessel function of the first kind (for Kaiser window)
static double bessel_i0(double x) {
    double sum = 1.0;
    double u = 1.0;
    double half_x = 0.5 * x;
    for (int i = 1; i < 30; ++i) {
        u *= (half_x / i);
        sum += u * u;
        if (u * u < 1e-12 * sum) break;
    }
    return sum;
}

std::shared_ptr<NDArray> hann_window(int64_t window_length, bool periodic) {
    if (window_length <= 0) throw std::invalid_argument("window_length must be positive");
    auto out = NDArray::create({window_length}, DataType::Float32);
    float* ptr = static_cast<float*>(out->raw_data());
    int64_t N = periodic ? window_length : (window_length > 1 ? window_length - 1 : 1);
    for (int64_t n = 0; n < window_length; ++n) {
        ptr[n] = 0.5f - 0.5f * std::cos(static_cast<float>(2.0 * M_PI * n / N));
    }
    return out;
}

std::shared_ptr<NDArray> hamming_window(int64_t window_length, bool periodic) {
    if (window_length <= 0) throw std::invalid_argument("window_length must be positive");
    auto out = NDArray::create({window_length}, DataType::Float32);
    float* ptr = static_cast<float*>(out->raw_data());
    int64_t N = periodic ? window_length : (window_length > 1 ? window_length - 1 : 1);
    for (int64_t n = 0; n < window_length; ++n) {
        ptr[n] = 0.54f - 0.46f * std::cos(static_cast<float>(2.0 * M_PI * n / N));
    }
    return out;
}

std::shared_ptr<NDArray> blackman_window(int64_t window_length, bool periodic) {
    if (window_length <= 0) throw std::invalid_argument("window_length must be positive");
    auto out = NDArray::create({window_length}, DataType::Float32);
    float* ptr = static_cast<float*>(out->raw_data());
    int64_t N = periodic ? window_length : (window_length > 1 ? window_length - 1 : 1);
    for (int64_t n = 0; n < window_length; ++n) {
        float a = static_cast<float>(2.0 * M_PI * n / N);
        ptr[n] = 0.42f - 0.50f * std::cos(a) + 0.08f * std::cos(2.0f * a);
    }
    return out;
}

std::shared_ptr<NDArray> bartlett_window(int64_t window_length) {
    if (window_length <= 0) throw std::invalid_argument("window_length must be positive");
    auto out = NDArray::create({window_length}, DataType::Float32);
    float* ptr = static_cast<float*>(out->raw_data());
    if (window_length == 1) {
        ptr[0] = 1.0f;
        return out;
    }
    float denom = static_cast<float>(window_length - 1);
    for (int64_t n = 0; n < window_length; ++n) {
        ptr[n] = 1.0f - std::abs((2.0f * n - denom) / denom);
    }
    return out;
}

std::shared_ptr<NDArray> kaiser_window(int64_t window_length, double beta) {
    if (window_length <= 0) throw std::invalid_argument("window_length must be positive");
    auto out = NDArray::create({window_length}, DataType::Float32);
    float* ptr = static_cast<float*>(out->raw_data());
    if (window_length == 1) {
        ptr[0] = 1.0f;
        return out;
    }
    double denom = bessel_i0(beta);
    double M = static_cast<double>(window_length - 1);
    for (int64_t n = 0; n < window_length; ++n) {
        double val = (2.0 * n) / M - 1.0;
        double arg = std::max(0.0, 1.0 - val * val);
        ptr[n] = static_cast<float>(bessel_i0(beta * std::sqrt(arg)) / denom);
    }
    return out;
}

std::shared_ptr<NDArray> stft(const NDArray& signal,
                              int64_t n_fft,
                              int64_t hop_length,
                              int64_t win_length,
                              const NDArray* window,
                              bool center,
                              PadMode pad_mode,
                              bool normalized,
                              bool onesided) {
    (void)pad_mode;
    if (win_length <= 0) win_length = n_fft;
    if (hop_length <= 0) hop_length = n_fft / 4;

    const float* sig_ptr = static_cast<const float*>(signal.raw_data());
    int64_t sig_len = signal.size();

    std::vector<float> padded_signal;
    int64_t pad_amount = center ? (n_fft / 2) : 0;
    if (center && pad_amount > 0) {
        padded_signal.resize(sig_len + 2 * pad_amount);
        // Reflection padding
        for (int64_t i = 0; i < pad_amount; ++i) {
            int64_t ref_idx = pad_amount - i;
            padded_signal[i] = (ref_idx < sig_len) ? sig_ptr[ref_idx] : 0.0f;
        }
        std::copy(sig_ptr, sig_ptr + sig_len, padded_signal.begin() + pad_amount);
        for (int64_t i = 0; i < pad_amount; ++i) {
            int64_t ref_idx = sig_len - 2 - i;
            padded_signal[pad_amount + sig_len + i] = (ref_idx >= 0) ? sig_ptr[ref_idx] : 0.0f;
        }
    } else {
        padded_signal.assign(sig_ptr, sig_ptr + sig_len);
    }

    int64_t total_len = static_cast<int64_t>(padded_signal.size());
    if (total_len < n_fft) {
        padded_signal.resize(n_fft, 0.0f);
        total_len = n_fft;
    }

    int64_t num_frames = (total_len - n_fft) / hop_length + 1;
    int64_t num_bins = onesided ? (n_fft / 2 + 1) : n_fft;

    // Default Hann window if none supplied
    std::shared_ptr<NDArray> default_win;
    const float* win_ptr = nullptr;
    if (window) {
        win_ptr = static_cast<const float*>(window->raw_data());
    } else {
        default_win = hann_window(win_length, true);
        win_ptr = static_cast<const float*>(default_win->raw_data());
    }

    // Output shape: [num_frames, num_bins, 2] (real, imag)
    auto out = NDArray::create({num_frames, num_bins, 2}, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());

    float norm_factor = normalized ? (1.0f / std::sqrt(static_cast<float>(n_fft))) : 1.0f;

    for (int64_t f = 0; f < num_frames; ++f) {
        int64_t frame_start = f * hop_length;
        std::vector<float> windowed_frame(n_fft, 0.0f);

        for (int64_t i = 0; i < win_length; ++i) {
            if (frame_start + i < total_len) {
                windowed_frame[i] = padded_signal[frame_start + i] * win_ptr[i];
            }
        }

        // Discrete Fourier Transform for this frame
        for (int64_t k = 0; k < num_bins; ++k) {
            float real_acc = 0.0f;
            float imag_acc = 0.0f;
            double angle_step = -2.0 * M_PI * k / static_cast<double>(n_fft);

            for (int64_t n = 0; n < n_fft; ++n) {
                double angle = angle_step * n;
                real_acc += windowed_frame[n] * static_cast<float>(std::cos(angle));
                imag_acc += windowed_frame[n] * static_cast<float>(std::sin(angle));
            }

            int64_t out_idx = (f * num_bins + k) * 2;
            out_ptr[out_idx + 0] = real_acc * norm_factor;
            out_ptr[out_idx + 1] = imag_acc * norm_factor;
        }
    }

    return out;
}

std::shared_ptr<NDArray> istft(const NDArray& stft_tensor,
                               int64_t n_fft,
                               int64_t hop_length,
                               int64_t win_length,
                               const NDArray* window,
                               bool center,
                               bool normalized,
                               bool onesided,
                               int64_t target_length) {
    (void)onesided;
    if (win_length <= 0) win_length = n_fft;
    if (hop_length <= 0) hop_length = n_fft / 4;

    const auto& shape = stft_tensor.shape();
    if (shape.size() < 3) throw std::invalid_argument("stft_tensor must be 3D [frames, bins, 2]");
    int64_t num_frames = shape[0];
    int64_t num_bins = shape[1];
    const float* in_ptr = static_cast<const float*>(stft_tensor.raw_data());

    std::shared_ptr<NDArray> default_win;
    const float* win_ptr = nullptr;
    if (window) {
        win_ptr = static_cast<const float*>(window->raw_data());
    } else {
        default_win = hann_window(win_length, true);
        win_ptr = static_cast<const float*>(default_win->raw_data());
    }

    int64_t total_reconstructed_len = (num_frames - 1) * hop_length + n_fft;
    std::vector<float> signal_acc(total_reconstructed_len, 0.0f);
    std::vector<float> window_acc(total_reconstructed_len, 0.0f);

    float norm_factor = normalized ? std::sqrt(static_cast<float>(n_fft)) : 1.0f;

    for (int64_t f = 0; f < num_frames; ++f) {
        int64_t frame_start = f * hop_length;
        std::vector<float> frame_rec(n_fft, 0.0f);

        // Inverse DFT from frequency bins
        for (int64_t n = 0; n < n_fft; ++n) {
            float sum = 0.0f;
            // k = 0
            int64_t idx0 = (f * num_bins + 0) * 2;
            sum += in_ptr[idx0 + 0];

            // 0 < k < n_fft / 2 (positive and negative conjugate frequencies)
            for (int64_t k = 1; k < num_bins; ++k) {
                int64_t idx_k = (f * num_bins + k) * 2;
                float r = in_ptr[idx_k + 0];
                float im = in_ptr[idx_k + 1];
                double angle = 2.0 * M_PI * k * n / static_cast<double>(n_fft);
                float c = static_cast<float>(std::cos(angle));
                float s = static_cast<float>(std::sin(angle));

                if (k == n_fft / 2 && (n_fft % 2 == 0)) {
                    sum += (r * c - im * s); // Nyquist bin
                } else {
                    sum += 2.0f * (r * c - im * s); // Conjugate pair
                }
            }

            frame_rec[n] = (sum / static_cast<float>(n_fft)) * norm_factor;
        }

        // Apply synthesis window and accumulate
        for (int64_t n = 0; n < win_length; ++n) {
            signal_acc[frame_start + n] += frame_rec[n] * win_ptr[n];
            window_acc[frame_start + n] += win_ptr[n] * win_ptr[n];
        }
    }

    // Normalize by window energy envelope
    for (int64_t i = 0; i < total_reconstructed_len; ++i) {
        if (window_acc[i] > 1e-4f) {
            signal_acc[i] /= window_acc[i];
        }
    }

    // Trim center padding if requested
    int64_t start_idx = center ? (n_fft / 2) : 0;
    int64_t final_len = target_length > 0 ? target_length : (total_reconstructed_len - 2 * start_idx);
    if (final_len <= 0) final_len = 1;

    auto out = NDArray::create({final_len}, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());
    for (int64_t i = 0; i < final_len; ++i) {
        int64_t src_i = start_idx + i;
        out_ptr[i] = (src_i >= 0 && src_i < total_reconstructed_len) ? signal_acc[src_i] : 0.0f;
    }

    return out;
}

std::shared_ptr<NDArray> magnitude_spectrogram(const NDArray& stft_tensor) {
    const auto& s = stft_tensor.shape();
    int64_t num_frames = s[0];
    int64_t num_bins = s[1];
    const float* in = static_cast<const float*>(stft_tensor.raw_data());

    auto out = NDArray::create({num_frames, num_bins}, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());

    for (int64_t i = 0; i < num_frames * num_bins; ++i) {
        float r = in[i * 2 + 0];
        float im = in[i * 2 + 1];
        out_ptr[i] = std::sqrt(r * r + im * im);
    }
    return out;
}

std::shared_ptr<NDArray> power_spectrogram(const NDArray& stft_tensor) {
    const auto& s = stft_tensor.shape();
    int64_t num_frames = s[0];
    int64_t num_bins = s[1];
    const float* in = static_cast<const float*>(stft_tensor.raw_data());

    auto out = NDArray::create({num_frames, num_bins}, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());

    for (int64_t i = 0; i < num_frames * num_bins; ++i) {
        float r = in[i * 2 + 0];
        float im = in[i * 2 + 1];
        out_ptr[i] = r * r + im * im;
    }
    return out;
}

static inline double hz_to_mel(double hz) {
    return 2595.0 * std::log10(1.0 + hz / 700.0);
}

static inline double mel_to_hz(double mel) {
    return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
}

std::shared_ptr<NDArray> mel_filterbank(int64_t n_mels,
                                        int64_t n_fft,
                                        double sample_rate,
                                        double f_min,
                                        double f_max,
                                        bool norm) {
    if (f_max <= 0.0) f_max = sample_rate / 2.0;
    int64_t num_bins = n_fft / 2 + 1;

    double mel_min = hz_to_mel(f_min);
    double mel_max = hz_to_mel(f_max);

    std::vector<double> mel_points(n_mels + 2);
    for (int64_t i = 0; i < n_mels + 2; ++i) {
        mel_points[i] = mel_min + i * (mel_max - mel_min) / (n_mels + 1);
    }

    std::vector<double> bin_points(n_mels + 2);
    for (int64_t i = 0; i < n_mels + 2; ++i) {
        double hz = mel_to_hz(mel_points[i]);
        bin_points[i] = (n_fft + 1) * hz / sample_rate;
    }

    auto out = NDArray::create({n_mels, num_bins}, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());
    std::fill(out_ptr, out_ptr + n_mels * num_bins, 0.0f);

    for (int64_t m = 0; m < n_mels; ++m) {
        double left = bin_points[m];
        double center = bin_points[m + 1];
        double right = bin_points[m + 2];

        for (int64_t k = 0; k < num_bins; ++k) {
            double weight = 0.0;
            if (k >= left && k <= center && (center > left)) {
                weight = (k - left) / (center - left);
            } else if (k > center && k <= right && (right > center)) {
                weight = (right - k) / (right - center);
            }

            if (norm && (right > left)) {
                double delta_hz = mel_to_hz(mel_points[m + 2]) - mel_to_hz(mel_points[m]);
                if (delta_hz > 0.0) {
                    weight *= (2.0 / delta_hz);
                }
            }

            out_ptr[m * num_bins + k] = static_cast<float>(weight);
        }
    }

    return out;
}

std::shared_ptr<NDArray> mel_spectrogram(const NDArray& spectrogram,
                                         const NDArray& mel_basis) {
    const auto& s_shape = spectrogram.shape();
    const auto& m_shape = mel_basis.shape();
    int64_t num_frames = s_shape[0];
    int64_t num_bins = s_shape[1];
    int64_t n_mels = m_shape[0];

    auto out = NDArray::create({num_frames, n_mels}, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());
    const float* s_ptr = static_cast<const float*>(spectrogram.raw_data());
    const float* m_ptr = static_cast<const float*>(mel_basis.raw_data());

    // Matrix multiply: [frames, bins] x [bins, n_mels] (transposed)
    for (int64_t f = 0; f < num_frames; ++f) {
        for (int64_t m = 0; m < n_mels; ++m) {
            float sum = 0.0f;
            for (int64_t k = 0; k < num_bins; ++k) {
                sum += s_ptr[f * num_bins + k] * m_ptr[m * num_bins + k];
            }
            out_ptr[f * n_mels + m] = sum;
        }
    }
    return out;
}

std::shared_ptr<NDArray> log_mel_spectrogram(const NDArray& mel_spec, double eps) {
    int64_t total = mel_spec.size();
    auto out = NDArray::create(mel_spec.shape(), DataType::Float32);
    const float* in = static_cast<const float*>(mel_spec.raw_data());
    float* out_ptr = static_cast<float*>(out->raw_data());
    float eps_f = static_cast<float>(eps);

    for (int64_t i = 0; i < total; ++i) {
        out_ptr[i] = std::log(std::max(eps_f, in[i]));
    }
    return out;
}

std::shared_ptr<NDArray> mfcc(const NDArray& log_mel_spec, int64_t n_mfcc) {
    const auto& shape = log_mel_spec.shape();
    int64_t num_frames = shape[0];
    int64_t n_mels = shape[1];
    if (n_mfcc > n_mels) n_mfcc = n_mels;

    auto out = NDArray::create({num_frames, n_mfcc}, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());
    const float* in = static_cast<const float*>(log_mel_spec.raw_data());

    // Orthonormal DCT Type-II
    float norm0 = std::sqrt(1.0f / static_cast<float>(n_mels));
    float norm_k = std::sqrt(2.0f / static_cast<float>(n_mels));

    for (int64_t f = 0; f < num_frames; ++f) {
        for (int64_t k = 0; k < n_mfcc; ++k) {
            float sum = 0.0f;
            for (int64_t m = 0; m < n_mels; ++m) {
                double angle = (M_PI * k * (2 * m + 1)) / (2.0 * n_mels);
                sum += in[f * n_mels + m] * static_cast<float>(std::cos(angle));
            }
            float factor = (k == 0) ? norm0 : norm_k;
            out_ptr[f * n_mfcc + k] = sum * factor;
        }
    }
    return out;
}

std::shared_ptr<NDArray> compute_deltas(const NDArray& features, int64_t order, int64_t width) {
    (void)order;
    const auto& shape = features.shape();
    int64_t num_frames = shape[0];
    int64_t num_features = shape[1];
    const float* in = static_cast<const float*>(features.raw_data());

    auto out = NDArray::create(shape, DataType::Float32);
    float* out_ptr = static_cast<float*>(out->raw_data());

    int64_t half_w = width / 2;
    if (half_w < 1) half_w = 1;

    float denom = 0.0f;
    for (int64_t n = 1; n <= half_w; ++n) {
        denom += 2.0f * n * n;
    }

    for (int64_t f = 0; f < num_frames; ++f) {
        for (int64_t d = 0; d < num_features; ++d) {
            float num = 0.0f;
            for (int64_t n = 1; n <= half_w; ++n) {
                int64_t f_plus = std::min(num_frames - 1, f + n);
                int64_t f_minus = std::max(int64_t(0), f - n);
                float diff = in[f_plus * num_features + d] - in[f_minus * num_features + d];
                num += n * diff;
            }
            out_ptr[f * num_features + d] = num / denom;
        }
    }
    return out;
}

} // namespace multimodal
} // namespace openkl
