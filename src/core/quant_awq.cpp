#include "openkl/quant/awq.hpp"
#include "openkl/quant/gemv.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <numeric>

namespace openkl {
namespace quant {

std::shared_ptr<NDArray> awq_profile_activations(const NDArray& X, float top_k_ratio) {
    (void)top_k_ratio;
    if (X.ndim() != 2) {
        throw std::invalid_argument("awq_profile_activations expects 2D activations [B, K]");
    }
    int64_t B = X.shape()[0];
    int64_t K = X.shape()[1];
    if (B == 0 || K == 0) {
        throw std::invalid_argument("awq_profile_activations: empty activations tensor");
    }

    auto s_X = NDArray::create({K}, DataType::Float32);
    const float* x_ptr = static_cast<const float*>(X.raw_data());
    float* s_ptr = static_cast<float*>(s_X->raw_data());

    std::fill(s_ptr, s_ptr + K, 0.0f);

    for (int64_t b = 0; b < B; ++b) {
        const float* row = x_ptr + b * K;
        #pragma clang loop vectorize(enable)
        for (int64_t k = 0; k < K; ++k) {
            s_ptr[k] += std::abs(row[k]);
        }
    }

    float inv_B = 1.0f / static_cast<float>(B);
    #pragma clang loop vectorize(enable)
    for (int64_t k = 0; k < K; ++k) {
        s_ptr[k] *= inv_B;
    }

    return s_X;
}

std::shared_ptr<NDArray> awq_compute_scale_factors(const NDArray& W,
                                                   const NDArray& s_X,
                                                   float alpha,
                                                   int group_size) {
    (void)group_size;
    if (W.ndim() != 2) {
        throw std::invalid_argument("awq_compute_scale_factors expects 2D weight matrix [M, K]");
    }
    int64_t K = W.shape()[1];
    if (static_cast<int64_t>(s_X.size()) != K) {
        throw std::invalid_argument("awq_compute_scale_factors: s_X length must match K");
    }

    auto scales = NDArray::create({K}, DataType::Float32);
    const float* sx_ptr = static_cast<const float*>(s_X.raw_data());
    float* s_ptr = static_cast<float*>(scales->raw_data());

    float sum_scale = 0.0f;
    for (int64_t k = 0; k < K; ++k) {
        float val = std::pow(std::max(1e-6f, sx_ptr[k]), alpha);
        s_ptr[k] = val;
        sum_scale += val;
    }

    float mean_scale = sum_scale / static_cast<float>(K);
    float inv_mean = (mean_scale > 1e-7f) ? (1.0f / mean_scale) : 1.0f;

    #pragma clang loop vectorize(enable)
    for (int64_t k = 0; k < K; ++k) {
        float normalized = s_ptr[k] * inv_mean;
        s_ptr[k] = std::clamp(normalized, 1e-4f, 1e4f);
    }

    return scales;
}

AWQQuantResult awq_quantize(const NDArray& W,
                            const NDArray& channel_scales,
                            int bits,
                            int group_size) {
    if (W.ndim() != 2) {
        throw std::invalid_argument("awq_quantize expects 2D weight matrix [M, K]");
    }
    int64_t M = W.shape()[0];
    int64_t K = W.shape()[1];
    if (static_cast<int64_t>(channel_scales.size()) != K) {
        throw std::invalid_argument("awq_quantize: channel_scales length must match K");
    }

    int64_t num_groups = (K + group_size - 1) / group_size;
    float max_q = static_cast<float>((1 << bits) - 1);

    auto scales = NDArray::create({M, num_groups}, DataType::Float32);
    auto zeros = NDArray::create({M, num_groups}, DataType::Float32);
    auto q_float = NDArray::create({M, K}, DataType::Float32);

    const float* w_ptr = static_cast<const float*>(W.raw_data());
    const float* cs_ptr = static_cast<const float*>(channel_scales.raw_data());
    float* s_ptr = static_cast<float*>(scales->raw_data());
    float* z_ptr = static_cast<float*>(zeros->raw_data());
    float* qf_ptr = static_cast<float*>(q_float->raw_data());

    for (int64_t m = 0; m < M; ++m) {
        const float* w_row = w_ptr + m * K;
        float* qf_row = qf_ptr + m * K;
        float* s_row = s_ptr + m * num_groups;
        float* z_row = z_ptr + m * num_groups;

        for (int64_t g = 0; g < num_groups; ++g) {
            int64_t k_start = g * group_size;
            int64_t k_end = std::min(K, (g + 1) * group_size);

            float min_val = 1e9f;
            float max_val = -1e9f;

            for (int64_t k = k_start; k < k_end; ++k) {
                float w_scaled = w_row[k] * cs_ptr[k];
                if (w_scaled < min_val) min_val = w_scaled;
                if (w_scaled > max_val) max_val = w_scaled;
            }

            float range = max_val - min_val;
            float scale = (range > 1e-7f) ? (range / max_q) : 1e-6f;
            float zero = std::round(-min_val / scale);
            zero = std::clamp(zero, 0.0f, max_q);

            s_row[g] = scale;
            z_row[g] = zero;

            #pragma clang loop vectorize(enable)
            for (int64_t k = k_start; k < k_end; ++k) {
                float w_scaled = w_row[k] * cs_ptr[k];
                float q = std::round(w_scaled / scale) + zero;
                qf_row[k] = std::clamp(q, 0.0f, max_q);
            }
        }
    }

    std::shared_ptr<NDArray> qweight;
    if (bits == 4) {
        qweight = pack_int4(*q_float);
    } else if (bits == 2) {
        qweight = pack_int2(*q_float);
    } else if (bits == 3) {
        qweight = pack_int3(*q_float);
    } else {
        qweight = q_float;
    }

    AWQQuantResult res;
    res.qweight = qweight;
    res.scales = scales;
    res.zeros = zeros;
    res.channel_scales = std::make_shared<NDArray>(channel_scales);
    res.bits = bits;
    res.group_size = group_size;
    res.in_features = static_cast<int>(K);
    res.out_features = static_cast<int>(M);
    return res;
}

AWQQuantResult awq_quantize_layer(const NDArray& W,
                                  const NDArray& X_calib,
                                  int bits,
                                  int group_size,
                                  float alpha) {
    auto s_X = awq_profile_activations(X_calib);
    auto channel_scales = awq_compute_scale_factors(W, *s_X, alpha, group_size);
    return awq_quantize(W, *channel_scales, bits, group_size);
}

} // namespace quant
} // namespace openkl
