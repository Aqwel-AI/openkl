#include "openkl/diffusion/attention.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <vector>

namespace openkl {
namespace diffusion {

std::shared_ptr<NDArray> adaln_modulate(const NDArray& x,
                                        const NDArray& gamma,
                                        const NDArray& beta,
                                        float eps) {
    if (x.ndim() < 2) {
        throw std::invalid_argument("adaln_modulate: x must have at least 2 dimensions [B, ..., D]");
    }
    int64_t B = x.shape()[0];
    int64_t D = x.shape().back();
    int64_t total = x.size();
    int64_t N = total / (B * D); // Number of spatial/token positions per batch item

    if (gamma.shape().back() != D || beta.shape().back() != D) {
        throw std::invalid_argument("adaln_modulate: gamma and beta last dimension must match x's last dimension D=" +
                                    std::to_string(D));
    }

    auto out = NDArray::create(x.shape(), DataType::Float32);
    const float* px = static_cast<const float*>(x.raw_data());
    const float* pgamma = static_cast<const float*>(gamma.raw_data());
    const float* pbeta = static_cast<const float*>(beta.raw_data());
    float* pout = static_cast<float*>(out->raw_data());

    bool gamma_has_batch = (gamma.size() >= B * D);
    bool beta_has_batch = (beta.size() >= B * D);

    for (int64_t b = 0; b < B; ++b) {
        const float* g_ptr = gamma_has_batch ? (pgamma + b * D) : pgamma;
        const float* b_ptr = beta_has_batch ? (pbeta + b * D) : pbeta;

        for (int64_t n = 0; n < N; ++n) {
            int64_t offset = (b * N + n) * D;

            // 1. Compute mean
            float sum = 0.0f;
            #pragma clang loop vectorize(enable)
            for (int64_t d = 0; d < D; ++d) {
                sum += px[offset + d];
            }
            float mean = sum / static_cast<float>(D);

            // 2. Compute variance
            float var_sum = 0.0f;
            #pragma clang loop vectorize(enable)
            for (int64_t d = 0; d < D; ++d) {
                float diff = px[offset + d] - mean;
                var_sum += diff * diff;
            }
            float inv_std = 1.0f / std::sqrt(var_sum / static_cast<float>(D) + eps);

            // 3. Modulate: ( (x - mean) * inv_std ) * (1 + gamma) + beta
            #pragma clang loop vectorize(enable)
            for (int64_t d = 0; d < D; ++d) {
                float norm_val = (px[offset + d] - mean) * inv_std;
                pout[offset + d] = norm_val * (1.0f + g_ptr[d]) + b_ptr[d];
            }
        }
    }
    return out;
}

std::shared_ptr<NDArray> adaln_scale_shift(const NDArray& norm_x,
                                           const NDArray& gamma,
                                           const NDArray& beta) {
    if (norm_x.ndim() < 2) {
        throw std::invalid_argument("adaln_scale_shift: norm_x must have at least 2 dimensions");
    }
    int64_t B = norm_x.shape()[0];
    int64_t D = norm_x.shape().back();
    int64_t total = norm_x.size();
    int64_t N = total / (B * D);

    if (gamma.shape().back() != D || beta.shape().back() != D) {
        throw std::invalid_argument("adaln_scale_shift: gamma and beta last dimension must match D");
    }

    auto out = NDArray::create(norm_x.shape(), DataType::Float32);
    const float* px = static_cast<const float*>(norm_x.raw_data());
    const float* pgamma = static_cast<const float*>(gamma.raw_data());
    const float* pbeta = static_cast<const float*>(beta.raw_data());
    float* pout = static_cast<float*>(out->raw_data());

    bool gamma_has_batch = (gamma.size() >= B * D);
    bool beta_has_batch = (beta.size() >= B * D);

    for (int64_t b = 0; b < B; ++b) {
        const float* g_ptr = gamma_has_batch ? (pgamma + b * D) : pgamma;
        const float* b_ptr = beta_has_batch ? (pbeta + b * D) : pbeta;

        for (int64_t n = 0; n < N; ++n) {
            int64_t offset = (b * N + n) * D;
            #pragma clang loop vectorize(enable)
            for (int64_t d = 0; d < D; ++d) {
                pout[offset + d] = px[offset + d] * (1.0f + g_ptr[d]) + b_ptr[d];
            }
        }
    }
    return out;
}

std::shared_ptr<NDArray> gated_residual(const NDArray& x,
                                        const NDArray& branch_output,
                                        const NDArray& alpha) {
    if (x.shape() != branch_output.shape()) {
        throw std::invalid_argument("gated_residual: x and branch_output must have identical shapes");
    }
    int64_t B = x.shape()[0];
    int64_t D = x.shape().back();
    int64_t total = x.size();
    int64_t N = total / (B * D);

    if (alpha.shape().back() != D) {
        throw std::invalid_argument("gated_residual: alpha last dimension must match D");
    }

    auto out = NDArray::create(x.shape(), DataType::Float32);
    const float* px = static_cast<const float*>(x.raw_data());
    const float* pb = static_cast<const float*>(branch_output.raw_data());
    const float* pa = static_cast<const float*>(alpha.raw_data());
    float* pout = static_cast<float*>(out->raw_data());

    bool alpha_has_batch = (alpha.size() >= B * D);

    for (int64_t b = 0; b < B; ++b) {
        const float* a_ptr = alpha_has_batch ? (pa + b * D) : pa;
        for (int64_t n = 0; n < N; ++n) {
            int64_t offset = (b * N + n) * D;
            #pragma clang loop vectorize(enable)
            for (int64_t d = 0; d < D; ++d) {
                pout[offset + d] = px[offset + d] + a_ptr[d] * pb[offset + d];
            }
        }
    }
    return out;
}

std::shared_ptr<NDArray> spatial_cross_attention(const NDArray& Q,
                                                 const NDArray& K,
                                                 const NDArray& V,
                                                 int64_t num_heads,
                                                 float scale,
                                                 const NDArray* mask) {
    if (Q.ndim() != 3 || K.ndim() != 3 || V.ndim() != 3) {
        throw std::invalid_argument("spatial_cross_attention: Q, K, V must be 3D [B, L, D]");
    }
    int64_t B = Q.shape()[0];
    int64_t L_q = Q.shape()[1];
    int64_t D = Q.shape()[2];

    int64_t B_k = K.shape()[0];
    int64_t L_k = K.shape()[1];
    int64_t D_k = K.shape()[2];

    int64_t B_v = V.shape()[0];
    int64_t L_v = V.shape()[1];
    int64_t D_v = V.shape()[2];

    if (B != B_k || B != B_v) {
        throw std::invalid_argument("spatial_cross_attention: Batch sizes must match");
    }
    if (L_k != L_v || D_k != D_v) {
        throw std::invalid_argument("spatial_cross_attention: K and V dimensions must match");
    }
    if (D != D_k) {
        throw std::invalid_argument("spatial_cross_attention: Q and K/V hidden dimension D must match");
    }
    if (num_heads <= 0 || D % num_heads != 0) {
        throw std::invalid_argument("spatial_cross_attention: D (" + std::to_string(D) +
                                    ") must be divisible by num_heads (" + std::to_string(num_heads) + ")");
    }

    int64_t head_dim = D / num_heads;
    if (scale <= 0.0f) {
        scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    }

    auto out = NDArray::create({B, L_q, D}, DataType::Float32);

    const float* pQ = static_cast<const float*>(Q.raw_data());
    const float* pK = static_cast<const float*>(K.raw_data());
    const float* pV = static_cast<const float*>(V.raw_data());
    const float* pMask = mask ? static_cast<const float*>(mask->raw_data()) : nullptr;
    float* pOut = static_cast<float*>(out->raw_data());

    std::vector<float> scores(L_k);

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t h = 0; h < num_heads; ++h) {
            int64_t head_offset = h * head_dim;

            for (int64_t i = 0; i < L_q; ++i) {
                const float* q_vec = pQ + (b * L_q + i) * D + head_offset;

                // 1. Compute dot products: Q_i dot K_j * scale
                float max_score = -1e30f;
                for (int64_t j = 0; j < L_k; ++j) {
                    const float* k_vec = pK + (b * L_k + j) * D + head_offset;
                    float dot = 0.0f;
                    #pragma clang loop vectorize(enable)
                    for (int64_t d = 0; d < head_dim; ++d) {
                        dot += q_vec[d] * k_vec[d];
                    }
                    float score = dot * scale;
                    if (pMask) {
                        // Support mask [B, 1, L_q, L_k] or [B, num_heads, L_q, L_k] or [L_q, L_k]
                        int64_t m_idx = (mask->size() == B * num_heads * L_q * L_k)
                                        ? ((b * num_heads + h) * L_q + i) * L_k + j
                                        : (mask->size() == B * L_q * L_k)
                                        ? (b * L_q + i) * L_k + j
                                        : (i * L_k + j);
                        score += pMask[m_idx];
                    }
                    scores[j] = score;
                    if (score > max_score) {
                        max_score = score;
                    }
                }

                // 2. Softmax over j
                float sum_exp = 0.0f;
                for (int64_t j = 0; j < L_k; ++j) {
                    float e = std::exp(scores[j] - max_score);
                    scores[j] = e;
                    sum_exp += e;
                }
                float inv_sum = 1.0f / (sum_exp > 1e-12f ? sum_exp : 1.0f);
                for (int64_t j = 0; j < L_k; ++j) {
                    scores[j] *= inv_sum;
                }

                // 3. Weighted sum of V_j
                float* out_vec = pOut + (b * L_q + i) * D + head_offset;
                std::memset(out_vec, 0, head_dim * sizeof(float));

                for (int64_t j = 0; j < L_k; ++j) {
                    float p = scores[j];
                    const float* v_vec = pV + (b * L_k + j) * D + head_offset;
                    #pragma clang loop vectorize(enable)
                    for (int64_t d = 0; d < head_dim; ++d) {
                        out_vec[d] += p * v_vec[d];
                    }
                }
            }
        }
    }

    return out;
}

std::shared_ptr<NDArray> spatial_self_attention(const NDArray& x,
                                                int64_t num_heads,
                                                float scale,
                                                const NDArray* mask) {
    return spatial_cross_attention(x, x, x, num_heads, scale, mask);
}

} // namespace diffusion
} // namespace openkl
