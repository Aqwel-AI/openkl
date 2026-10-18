#include "openkl/mamba/causal_conv1d.hpp"
#include <cmath>
#include <stdexcept>
#include <cstring>

namespace openkl {
namespace mamba {

static inline float apply_act(float x, const std::string& act) {
    if (act == "silu") {
        return x / (1.0f + std::exp(-x));
    } else if (act == "gelu") {
        constexpr float sqrt_2_over_pi = 0.7978845608f;
        return 0.5f * x * (1.0f + std::tanh(sqrt_2_over_pi * (x + 0.044715f * x * x * x)));
    }
    return x;
}

std::shared_ptr<NDArray> causal_conv1d(const NDArray& input,
                                       const NDArray& weight,
                                       const NDArray* bias,
                                       const std::string& activation) {
    if (input.ndim() != 3) {
        throw std::invalid_argument("input must be 3D [B, D, L] in causal_conv1d");
    }

    int64_t B = input.shape()[0];
    int64_t D = input.shape()[1];
    int64_t L = input.shape()[2];

    int64_t K = 0;
    if (weight.ndim() == 3) {
        if (weight.shape()[0] != D || weight.shape()[1] != 1) {
            throw std::invalid_argument("weight must be [D, 1, K]");
        }
        K = weight.shape()[2];
    } else if (weight.ndim() == 2) {
        if (weight.shape()[0] != D) {
            throw std::invalid_argument("weight must be [D, K]");
        }
        K = weight.shape()[1];
    } else {
        throw std::invalid_argument("weight must be 2D [D, K] or 3D [D, 1, K]");
    }

    const float* b_vec = nullptr;
    if (bias) {
        if (bias->ndim() != 1 || bias->shape()[0] != D) {
            throw std::invalid_argument("bias must be [D]");
        }
        b_vec = static_cast<const float*>(bias->raw_data());
    }

    auto output = NDArray::create({B, D, L}, DataType::Float32);

    const float* in_ptr = static_cast<const float*>(input.raw_data());
    const float* w_ptr = static_cast<const float*>(weight.raw_data());
    float* out_ptr = static_cast<float*>(output->raw_data());

    #pragma omp parallel for collapse(2) schedule(static)
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t d = 0; d < D; ++d) {
            const float* w_d = w_ptr + d * K;
            float b_val = b_vec ? b_vec[d] : 0.0f;
            int64_t bd_offset = (b * D + d) * L;

            for (int64_t t = 0; t < L; ++t) {
                float acc = b_val;
                for (int64_t k = 0; k < K; ++k) {
                    int64_t in_t = t - (K - 1 - k);
                    if (in_t >= 0) {
                        acc += w_d[k] * in_ptr[bd_offset + in_t];
                    }
                }
                out_ptr[bd_offset + t] = apply_act(acc, activation);
            }
        }
    }

    return output;
}

std::shared_ptr<NDArray> causal_conv1d_update(const NDArray& x_t,
                                              NDArray& conv_state,
                                              const NDArray& weight,
                                              const NDArray* bias,
                                              const std::string& activation) {
    if (x_t.ndim() != 2) {
        throw std::invalid_argument("x_t must be 2D [B, D] in causal_conv1d_update");
    }

    int64_t B = x_t.shape()[0];
    int64_t D = x_t.shape()[1];

    int64_t K = 0;
    if (weight.ndim() == 3) {
        K = weight.shape()[2];
    } else if (weight.ndim() == 2) {
        K = weight.shape()[1];
    } else {
        throw std::invalid_argument("weight must be 2D [D, K] or 3D [D, 1, K]");
    }

    if (conv_state.ndim() != 3 || conv_state.shape()[0] != B ||
        conv_state.shape()[1] != D || conv_state.shape()[2] != K - 1) {
        throw std::invalid_argument("conv_state must be [B, D, K - 1]");
    }

    const float* b_vec = nullptr;
    if (bias) {
        b_vec = static_cast<const float*>(bias->raw_data());
    }

    auto output = NDArray::create({B, D}, DataType::Float32);

    const float* x_ptr = static_cast<const float*>(x_t.raw_data());
    float* state_ptr = static_cast<float*>(conv_state.raw_data());
    const float* w_ptr = static_cast<const float*>(weight.raw_data());
    float* out_ptr = static_cast<float*>(output->raw_data());

    int64_t state_len = K - 1;

    #pragma omp parallel for collapse(2) schedule(static)
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t d = 0; d < D; ++d) {
            const float* w_d = w_ptr + d * K;
            float* s_d = state_ptr + (b * D + d) * state_len;
            float cur_x = x_ptr[b * D + d];
            float b_val = b_vec ? b_vec[d] : 0.0f;

            float acc = b_val;
            // First K - 1 tokens from conv_state
            for (int64_t k = 0; k < state_len; ++k) {
                acc += w_d[k] * s_d[k];
            }
            // Last token is current input x_t
            acc += w_d[K - 1] * cur_x;

            out_ptr[b * D + d] = apply_act(acc, activation);

            // Shift conv_state and append cur_x
            for (int64_t k = 0; k < state_len - 1; ++k) {
                s_d[k] = s_d[k + 1];
            }
            if (state_len > 0) {
                s_d[state_len - 1] = cur_x;
            }
        }
    }

    return output;
}

} // namespace mamba
} // namespace openkl
