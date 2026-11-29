#include "openkl/quant/gptq.hpp"
#include "openkl/quant/gemv.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <vector>

namespace openkl {
namespace quant {

std::shared_ptr<NDArray> gptq_compute_hessian(const NDArray& X) {
    if (X.ndim() != 2) {
        throw std::invalid_argument("gptq_compute_hessian expects 2D activations [B, K]");
    }
    int64_t B = X.shape()[0];
    int64_t K = X.shape()[1];
    if (B == 0 || K == 0) {
        throw std::invalid_argument("gptq_compute_hessian: empty activations tensor");
    }

    auto H = NDArray::create({K, K}, DataType::Float32);
    const float* x_ptr = static_cast<const float*>(X.raw_data());
    float* h_ptr = static_cast<float*>(H->raw_data());

    std::fill(h_ptr, h_ptr + K * K, 0.0f);

    float scale = 2.0f / static_cast<float>(B);

    for (int64_t b = 0; b < B; ++b) {
        const float* row = x_ptr + b * K;
        for (int64_t i = 0; i < K; ++i) {
            float xi = row[i];
            float* h_row = h_ptr + i * K;
            #pragma clang loop vectorize(enable)
            for (int64_t j = 0; j < K; ++j) {
                h_row[j] += xi * row[j] * scale;
            }
        }
    }

    return H;
}

std::shared_ptr<NDArray> gptq_invert_hessian(const NDArray& H, float damping) {
    if (H.ndim() != 2 || H.shape()[0] != H.shape()[1]) {
        throw std::invalid_argument("gptq_invert_hessian expects square Hessian [K, K]");
    }
    int64_t K = H.shape()[0];
    const float* h_in = static_cast<const float*>(H.raw_data());

    // 1. Damped Hessian: H_damp = H + damping * mean(diag(H)) * I
    std::vector<float> A(K * K);
    std::memcpy(A.data(), h_in, K * K * sizeof(float));

    float diag_sum = 0.0f;
    for (int64_t i = 0; i < K; ++i) {
        diag_sum += A[i * K + i];
    }
    float diag_mean = diag_sum / static_cast<float>(K);
    float damp_val = std::max(1e-5f, damping * diag_mean);

    for (int64_t i = 0; i < K; ++i) {
        A[i * K + i] += damp_val;
    }

    // 2. Cholesky decomposition A = L * L^T
    std::vector<float> L(K * K, 0.0f);
    for (int64_t i = 0; i < K; ++i) {
        for (int64_t j = 0; j <= i; ++j) {
            float sum = 0.0f;
            for (int64_t k = 0; k < j; ++k) {
                sum += L[i * K + k] * L[j * K + k];
            }
            if (i == j) {
                float val = A[i * K + i] - sum;
                L[i * K + j] = std::sqrt(std::max(1e-8f, val));
            } else {
                L[i * K + j] = (A[i * K + j] - sum) / L[j * K + j];
            }
        }
    }

    // 3. Invert lower triangular matrix L -> L_inv
    std::vector<float> L_inv(K * K, 0.0f);
    for (int64_t i = 0; i < K; ++i) {
        L_inv[i * K + i] = 1.0f / L[i * K + i];
        for (int64_t j = 0; j < i; ++j) {
            float sum = 0.0f;
            for (int64_t k = j; k < i; ++k) {
                sum += L[i * K + k] * L_inv[k * K + j];
            }
            L_inv[i * K + j] = -sum / L[i * K + i];
        }
    }

    // 4. H_inv = L_inv^T * L_inv
    auto H_inv = NDArray::create({K, K}, DataType::Float32);
    float* out_ptr = static_cast<float*>(H_inv->raw_data());

    for (int64_t i = 0; i < K; ++i) {
        for (int64_t j = 0; j < K; ++j) {
            float sum = 0.0f;
            #pragma clang loop vectorize(enable)
            for (int64_t k = std::max(i, j); k < K; ++k) {
                sum += L_inv[k * K + i] * L_inv[k * K + j];
            }
            out_ptr[i * K + j] = sum;
        }
    }

    return H_inv;
}

GPTQQuantResult gptq_quantize(const NDArray& W,
                              const NDArray& H,
                              int bits,
                              int group_size,
                              float damping) {
    if (W.ndim() != 2) {
        throw std::invalid_argument("gptq_quantize expects 2D weight matrix [M, K]");
    }
    int64_t M = W.shape()[0];
    int64_t K = W.shape()[1];
    int64_t num_groups = (K + group_size - 1) / group_size;
    float max_q = static_cast<float>((1 << bits) - 1);

    auto H_inv = gptq_invert_hessian(H, damping);
    const float* hinv_ptr = static_cast<const float*>(H_inv->raw_data());

    // Copy W into working buffer
    std::vector<float> W_work(M * K);
    std::memcpy(W_work.data(), W.raw_data(), M * K * sizeof(float));

    auto scales = NDArray::create({M, num_groups}, DataType::Float32);
    auto zeros = NDArray::create({M, num_groups}, DataType::Float32);
    auto q_float = NDArray::create({M, K}, DataType::Float32);

    float* s_ptr = static_cast<float*>(scales->raw_data());
    float* z_ptr = static_cast<float*>(zeros->raw_data());
    float* qf_ptr = static_cast<float*>(q_float->raw_data());

    // Compute scales and zeros per group beforehand based on initial weights
    for (int64_t m = 0; m < M; ++m) {
        const float* w_row = W_work.data() + m * K;
        for (int64_t g = 0; g < num_groups; ++g) {
            int64_t k_start = g * group_size;
            int64_t k_end = std::min(K, (g + 1) * group_size);
            float min_val = 1e9f, max_val = -1e9f;
            for (int64_t k = k_start; k < k_end; ++k) {
                if (w_row[k] < min_val) min_val = w_row[k];
                if (w_row[k] > max_val) max_val = w_row[k];
            }
            float range = max_val - min_val;
            float scale = (range > 1e-7f) ? (range / max_q) : 1e-6f;
            float zero = std::clamp(std::round(-min_val / scale), 0.0f, max_q);
            s_ptr[m * num_groups + g] = scale;
            z_ptr[m * num_groups + g] = zero;
        }
    }

    // Iterative column-by-column quantization with Hessian error compensation
    for (int64_t j = 0; j < K; ++j) {
        int64_t g = j / group_size;
        float h_diag = hinv_ptr[j * K + j];
        float inv_h_diag = (std::abs(h_diag) > 1e-9f) ? (1.0f / h_diag) : 1.0f;

        for (int64_t m = 0; m < M; ++m) {
            float w_val = W_work[m * K + j];
            float scale = s_ptr[m * num_groups + g];
            float zero = z_ptr[m * num_groups + g];

            float q_val = std::clamp(std::round(w_val / scale) + zero, 0.0f, max_q);
            qf_ptr[m * K + j] = q_val;

            float w_dequant = (q_val - zero) * scale;
            float err = w_val - w_dequant;

            // Compensate remaining columns k > j
            float factor = err * inv_h_diag;
            #pragma clang loop vectorize(enable)
            for (int64_t k = j + 1; k < K; ++k) {
                W_work[m * K + k] -= factor * hinv_ptr[j * K + k];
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

    GPTQQuantResult res;
    res.qweight = qweight;
    res.scales = scales;
    res.zeros = zeros;
    res.bits = bits;
    res.group_size = group_size;
    res.in_features = static_cast<int>(K);
    res.out_features = static_cast<int>(M);
    return res;
}

GPTQQuantResult gptq_quantize_layer(const NDArray& W,
                                    const NDArray& X_calib,
                                    int bits,
                                    int group_size,
                                    float damping) {
    auto H = gptq_compute_hessian(X_calib);
    return gptq_quantize(W, *H, bits, group_size, damping);
}

} // namespace quant
} // namespace openkl
