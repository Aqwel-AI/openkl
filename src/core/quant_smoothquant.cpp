#include "openkl/quant/smoothquant.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <algorithm>

namespace openkl {
namespace quant {

std::shared_ptr<NDArray> smoothquant_compute_scales(const NDArray& act_max,
                                                    const NDArray& weight_max,
                                                    float alpha) {
    if (act_max.size() != weight_max.size()) {
        throw std::invalid_argument("smoothquant_compute_scales: act_max and weight_max size mismatch");
    }
    int64_t K = act_max.size();
    auto scales = NDArray::create({K}, DataType::Float32);

    const float* a_ptr = static_cast<const float*>(act_max.raw_data());
    const float* w_ptr = static_cast<const float*>(weight_max.raw_data());
    float* s_ptr = static_cast<float*>(scales->raw_data());

    float one_minus_alpha = 1.0f - alpha;

    #pragma clang loop vectorize(enable)
    for (int64_t k = 0; k < K; ++k) {
        float act_val = std::max(1e-6f, a_ptr[k]);
        float w_val = std::max(1e-6f, w_ptr[k]);
        float s = std::pow(act_val, alpha) / std::pow(w_val, one_minus_alpha);
        s_ptr[k] = std::clamp(s, 1e-5f, 1e5f);
    }

    return scales;
}

std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>>
smoothquant_transform(const NDArray& X,
                      const NDArray& W,
                      const NDArray& scales) {
    if (X.ndim() != 2 || W.ndim() != 2) {
        throw std::invalid_argument("smoothquant_transform expects 2D X [B, K] and W [M, K]");
    }
    int64_t B = X.shape()[0];
    int64_t K = X.shape()[1];
    int64_t M = W.shape()[0];
    if (W.shape()[1] != K || static_cast<int64_t>(scales.size()) != K) {
        throw std::invalid_argument("smoothquant_transform: inner dimension K mismatch");
    }

    auto X_smooth = NDArray::create({B, K}, DataType::Float32);
    auto W_smooth = NDArray::create({M, K}, DataType::Float32);

    const float* x_in = static_cast<const float*>(X.raw_data());
    const float* w_in = static_cast<const float*>(W.raw_data());
    const float* s_in = static_cast<const float*>(scales.raw_data());

    float* x_out = static_cast<float*>(X_smooth->raw_data());
    float* w_out = static_cast<float*>(W_smooth->raw_data());

    // X' = X * diag(s)^{-1}
    for (int64_t b = 0; b < B; ++b) {
        const float* row_in = x_in + b * K;
        float* row_out = x_out + b * K;
        #pragma clang loop vectorize(enable)
        for (int64_t k = 0; k < K; ++k) {
            row_out[k] = row_in[k] / s_in[k];
        }
    }

    // W' = diag(s) * W (per column scaling of W: W'[m, k] = W[m, k] * s[k])
    for (int64_t m = 0; m < M; ++m) {
        const float* row_in = w_in + m * K;
        float* row_out = w_out + m * K;
        #pragma clang loop vectorize(enable)
        for (int64_t k = 0; k < K; ++k) {
            row_out[k] = row_in[k] * s_in[k];
        }
    }

    return {X_smooth, W_smooth};
}

std::pair<std::shared_ptr<NDArray>, float>
quantize_int8_per_tensor(const NDArray& X) {
    int64_t N = X.size();
    const float* in_ptr = static_cast<const float*>(X.raw_data());

    float max_abs = 0.0f;
    for (int64_t i = 0; i < N; ++i) {
        float a = std::abs(in_ptr[i]);
        if (a > max_abs) max_abs = a;
    }

    float scale = (max_abs > 1e-7f) ? (max_abs / 127.0f) : 1.0f;
    float inv_scale = 1.0f / scale;

    auto X_int8 = NDArray::create(X.shape(), DataType::Int8);
    int8_t* out_ptr = static_cast<int8_t*>(X_int8->raw_data());

    #pragma clang loop vectorize(enable)
    for (int64_t i = 0; i < N; ++i) {
        float val = std::round(in_ptr[i] * inv_scale);
        out_ptr[i] = static_cast<int8_t>(std::clamp(val, -128.0f, 127.0f));
    }

    return {X_int8, scale};
}

std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>>
quantize_int8_per_channel(const NDArray& W) {
    if (W.ndim() != 2) {
        throw std::invalid_argument("quantize_int8_per_channel expects 2D W [M, K]");
    }
    int64_t M = W.shape()[0];
    int64_t K = W.shape()[1];

    auto W_int8 = NDArray::create({M, K}, DataType::Int8);
    auto w_scales = NDArray::create({M}, DataType::Float32);

    const float* in_ptr = static_cast<const float*>(W.raw_data());
    int8_t* out_ptr = static_cast<int8_t*>(W_int8->raw_data());
    float* s_ptr = static_cast<float*>(w_scales->raw_data());

    for (int64_t m = 0; m < M; ++m) {
        const float* row_in = in_ptr + m * K;
        int8_t* row_out = out_ptr + m * K;

        float max_abs = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            float a = std::abs(row_in[k]);
            if (a > max_abs) max_abs = a;
        }

        float scale = (max_abs > 1e-7f) ? (max_abs / 127.0f) : 1.0f;
        s_ptr[m] = scale;
        float inv_scale = 1.0f / scale;

        #pragma clang loop vectorize(enable)
        for (int64_t k = 0; k < K; ++k) {
            float val = std::round(row_in[k] * inv_scale);
            row_out[k] = static_cast<int8_t>(std::clamp(val, -128.0f, 127.0f));
        }
    }

    return {W_int8, w_scales};
}

std::shared_ptr<NDArray> w8a8_gemm(const NDArray& X_int8,
                                   const NDArray& W_int8,
                                   float x_scale,
                                   const NDArray& w_scales,
                                   const NDArray* bias) {
    if (X_int8.ndim() != 2 || W_int8.ndim() != 2) {
        throw std::invalid_argument("w8a8_gemm expects 2D X_int8 [B, K] and W_int8 [M, K]");
    }
    int64_t B = X_int8.shape()[0];
    int64_t K = X_int8.shape()[1];
    int64_t M = W_int8.shape()[0];
    if (W_int8.shape()[1] != K || static_cast<int64_t>(w_scales.size()) != M) {
        throw std::invalid_argument("w8a8_gemm: dimension mismatch");
    }

    auto Y = NDArray::create({B, M}, DataType::Float32);

    const int8_t* x_ptr = static_cast<const int8_t*>(X_int8.raw_data());
    const int8_t* w_ptr = static_cast<const int8_t*>(W_int8.raw_data());
    const float* s_ptr = static_cast<const float*>(w_scales.raw_data());
    const float* b_ptr = bias ? static_cast<const float*>(bias->raw_data()) : nullptr;
    float* y_ptr = static_cast<float*>(Y->raw_data());

    for (int64_t b = 0; b < B; ++b) {
        const int8_t* x_row = x_ptr + b * K;
        float* y_row = y_ptr + b * M;

        for (int64_t m = 0; m < M; ++m) {
            const int8_t* w_row = w_ptr + m * K;
            int32_t dot = 0;

            #pragma clang loop vectorize(enable)
            for (int64_t k = 0; k < K; ++k) {
                dot += static_cast<int32_t>(x_row[k]) * static_cast<int32_t>(w_row[k]);
            }

            float dequant = static_cast<float>(dot) * x_scale * s_ptr[m];
            if (b_ptr) dequant += b_ptr[m];
            y_row[m] = dequant;
        }
    }

    return Y;
}

} // namespace quant
} // namespace openkl
