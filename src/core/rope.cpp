#include "openkl/transformer/rope.hpp"
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <limits>

namespace openkl {
namespace transformer {

RoPEFreqs compute_rope_freqs(
    int64_t max_seq_len,
    int64_t dim,
    double base,
    double scale
) {
    if (dim % 2 != 0) {
        throw std::invalid_argument("compute_rope_freqs: dim must be even");
    }

    int64_t half_dim = dim / 2;
    auto cos_arr = NDArray::zeros({max_seq_len, half_dim}, DataType::Float32);
    auto sin_arr = NDArray::zeros({max_seq_len, half_dim}, DataType::Float32);

    float* cos_ptr = static_cast<float*>(cos_arr->raw_data());
    float* sin_ptr = static_cast<float*>(sin_arr->raw_data());

    std::vector<double> inv_freq(half_dim);
    for (int64_t i = 0; i < half_dim; ++i) {
        inv_freq[i] = (1.0 / std::pow(base, static_cast<double>(2 * i) / static_cast<double>(dim))) * scale;
    }

    for (int64_t pos = 0; pos < max_seq_len; ++pos) {
        for (int64_t i = 0; i < half_dim; ++i) {
            double angle = static_cast<double>(pos) * inv_freq[i];
            cos_ptr[pos * half_dim + i] = static_cast<float>(std::cos(angle));
            sin_ptr[pos * half_dim + i] = static_cast<float>(std::sin(angle));
        }
    }

    return RoPEFreqs{cos_arr, sin_arr};
}

std::shared_ptr<NDArray> apply_rotary_pos_emb(
    const NDArray& x,
    const NDArray& cos,
    const NDArray& sin,
    const std::string& mode
) {
    if (x.ndim() < 3 || x.ndim() > 4) {
        throw std::invalid_argument("apply_rotary_pos_emb: x must be 3D [B, N, d] or 4D [B, H, N, d] or [B, N, H, d]");
    }

    auto x_c = x.astype(DataType::Float32, false)->ascontiguousarray();
    auto cos_c = cos.astype(DataType::Float32, false)->ascontiguousarray();
    auto sin_c = sin.astype(DataType::Float32, false)->ascontiguousarray();

    const auto& shape = x_c->shape();
    auto out = NDArray::zeros(shape, DataType::Float32);

    const float* x_ptr = static_cast<const float*>(x_c->raw_data());
    const float* cos_ptr = static_cast<const float*>(cos_c->raw_data());
    const float* sin_ptr = static_cast<const float*>(sin_c->raw_data());
    float* out_ptr = static_cast<float*>(out->raw_data());

    if (x.ndim() == 4) {
        // Assume standard [B, H, N, d]
        int64_t B = shape[0];
        int64_t H = shape[1];
        int64_t N = shape[2];
        int64_t d = shape[3];
        int64_t half_d = d / 2;

        for (int64_t b = 0; b < B; ++b) {
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t n = 0; n < N; ++n) {
                    const float* x_vec = x_ptr + ((b * H + h) * N + n) * d;
                    float* out_vec = out_ptr + ((b * H + h) * N + n) * d;
                    const float* c_vec = cos_ptr + n * half_d;
                    const float* s_vec = sin_ptr + n * half_d;

                    if (mode == "split_half") {
                        for (int64_t k = 0; k < half_d; ++k) {
                            float x1 = x_vec[k];
                            float x2 = x_vec[k + half_d];
                            float c = c_vec[k];
                            float s = s_vec[k];

                            out_vec[k] = x1 * c - x2 * s;
                            out_vec[k + half_d] = x2 * c + x1 * s;
                        }
                    } else if (mode == "interleaved") {
                        for (int64_t k = 0; k < half_d; ++k) {
                            float x_even = x_vec[2 * k];
                            float x_odd = x_vec[2 * k + 1];
                            float c = c_vec[k];
                            float s = s_vec[k];

                            out_vec[2 * k] = x_even * c - x_odd * s;
                            out_vec[2 * k + 1] = x_even * s + x_odd * c;
                        }
                    } else {
                        throw std::invalid_argument("apply_rotary_pos_emb: unknown mode '" + mode + "'");
                    }
                }
            }
        }
    } else {
        // 3D [B, N, d]
        int64_t B = shape[0];
        int64_t N = shape[1];
        int64_t d = shape[2];
        int64_t half_d = d / 2;

        for (int64_t b = 0; b < B; ++b) {
            for (int64_t n = 0; n < N; ++n) {
                const float* x_vec = x_ptr + (b * N + n) * d;
                float* out_vec = out_ptr + (b * N + n) * d;
                const float* c_vec = cos_ptr + n * half_d;
                const float* s_vec = sin_ptr + n * half_d;

                if (mode == "split_half") {
                    for (int64_t k = 0; k < half_d; ++k) {
                        float x1 = x_vec[k];
                        float x2 = x_vec[k + half_d];
                        float c = c_vec[k];
                        float s = s_vec[k];

                        out_vec[k] = x1 * c - x2 * s;
                        out_vec[k + half_d] = x2 * c + x1 * s;
                    }
                } else if (mode == "interleaved") {
                    for (int64_t k = 0; k < half_d; ++k) {
                        float x_even = x_vec[2 * k];
                        float x_odd = x_vec[2 * k + 1];
                        float c = c_vec[k];
                        float s = s_vec[k];

                        out_vec[2 * k] = x_even * c - x_odd * s;
                        out_vec[2 * k + 1] = x_even * s + x_odd * c;
                    }
                } else {
                    throw std::invalid_argument("apply_rotary_pos_emb: unknown mode '" + mode + "'");
                }
            }
        }
    }

    return out;
}

std::shared_ptr<NDArray> rope_backward(
    const NDArray& grad_out,
    const NDArray& cos,
    const NDArray& sin,
    const std::string& mode
) {
    auto go_c = grad_out.astype(DataType::Float32, false)->ascontiguousarray();
    auto cos_c = cos.astype(DataType::Float32, false)->ascontiguousarray();
    auto sin_c = sin.astype(DataType::Float32, false)->ascontiguousarray();

    const auto& shape = go_c->shape();
    auto grad_in = NDArray::zeros(shape, DataType::Float32);

    const float* go_ptr = static_cast<const float*>(go_c->raw_data());
    const float* cos_ptr = static_cast<const float*>(cos_c->raw_data());
    const float* sin_ptr = static_cast<const float*>(sin_c->raw_data());
    float* gi_ptr = static_cast<float*>(grad_in->raw_data());

    if (grad_out.ndim() == 4) {
        int64_t B = shape[0];
        int64_t H = shape[1];
        int64_t N = shape[2];
        int64_t d = shape[3];
        int64_t half_d = d / 2;

        for (int64_t b = 0; b < B; ++b) {
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t n = 0; n < N; ++n) {
                    const float* dy_vec = go_ptr + ((b * H + h) * N + n) * d;
                    float* dx_vec = gi_ptr + ((b * H + h) * N + n) * d;
                    const float* c_vec = cos_ptr + n * half_d;
                    const float* s_vec = sin_ptr + n * half_d;

                    if (mode == "split_half") {
                        for (int64_t k = 0; k < half_d; ++k) {
                            float dy1 = dy_vec[k];
                            float dy2 = dy_vec[k + half_d];
                            float c = c_vec[k];
                            float s = s_vec[k];

                            // Adjoint rotation:
                            dx_vec[k] = dy1 * c + dy2 * s;
                            dx_vec[k + half_d] = dy2 * c - dy1 * s;
                        }
                    } else if (mode == "interleaved") {
                        for (int64_t k = 0; k < half_d; ++k) {
                            float dy_even = dy_vec[2 * k];
                            float dy_odd = dy_vec[2 * k + 1];
                            float c = c_vec[k];
                            float s = s_vec[k];

                            dx_vec[2 * k] = dy_even * c + dy_odd * s;
                            dx_vec[2 * k + 1] = -dy_even * s + dy_odd * c;
                        }
                    } else {
                        throw std::invalid_argument("rope_backward: unknown mode '" + mode + "'");
                    }
                }
            }
        }
    } else {
        int64_t B = shape[0];
        int64_t N = shape[1];
        int64_t d = shape[2];
        int64_t half_d = d / 2;

        for (int64_t b = 0; b < B; ++b) {
            for (int64_t n = 0; n < N; ++n) {
                const float* dy_vec = go_ptr + (b * N + n) * d;
                float* dx_vec = gi_ptr + (b * N + n) * d;
                const float* c_vec = cos_ptr + n * half_d;
                const float* s_vec = sin_ptr + n * half_d;

                if (mode == "split_half") {
                    for (int64_t k = 0; k < half_d; ++k) {
                        float dy1 = dy_vec[k];
                        float dy2 = dy_vec[k + half_d];
                        float c = c_vec[k];
                        float s = s_vec[k];

                        dx_vec[k] = dy1 * c + dy2 * s;
                        dx_vec[k + half_d] = dy2 * c - dy1 * s;
                    }
                } else if (mode == "interleaved") {
                    for (int64_t k = 0; k < half_d; ++k) {
                        float dy_even = dy_vec[2 * k];
                        float dy_odd = dy_vec[2 * k + 1];
                        float c = c_vec[k];
                        float s = s_vec[k];

                        dx_vec[2 * k] = dy_even * c + dy_odd * s;
                        dx_vec[2 * k + 1] = -dy_even * s + dy_odd * c;
                    }
                } else {
                    throw std::invalid_argument("rope_backward: unknown mode '" + mode + "'");
                }
            }
        }
    }

    return grad_in;
}

std::shared_ptr<NDArray> compute_alibi_bias(
    int64_t num_heads,
    int64_t seq_len_q,
    int64_t seq_len_k,
    bool causal
) {
    if (num_heads <= 0 || seq_len_q <= 0 || seq_len_k <= 0) {
        throw std::invalid_argument("compute_alibi_bias: dimensions must be positive");
    }

    auto alibi = NDArray::zeros({num_heads, seq_len_q, seq_len_k}, DataType::Float32);
    float* ptr = static_cast<float*>(alibi->raw_data());

    // Head slopes: m_h = 2^(-8 * (h+1) / num_heads)
    std::vector<float> slopes(num_heads);
    for (int64_t h = 0; h < num_heads; ++h) {
        slopes[h] = static_cast<float>(std::pow(2.0, -8.0 * static_cast<double>(h + 1) / static_cast<double>(num_heads)));
    }

    for (int64_t h = 0; h < num_heads; ++h) {
        float m = slopes[h];
        for (int64_t i = 0; i < seq_len_q; ++i) {
            for (int64_t j = 0; j < seq_len_k; ++j) {
                int64_t idx = (h * seq_len_q + i) * seq_len_k + j;
                if (causal && j > i) {
                    ptr[idx] = -1e9f;
                } else {
                    ptr[idx] = m * static_cast<float>(j - i);
                }
            }
        }
    }

    return alibi;
}

} // namespace transformer
} // namespace openkl
