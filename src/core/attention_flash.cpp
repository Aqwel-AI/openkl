#include "openkl/transformer/flash_attention.hpp"
#include <cmath>
#include <algorithm>
#include <vector>
#include <stdexcept>
#include <iostream>
#include <limits>
#include <thread>

#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif

namespace openkl {
namespace transformer {

FlashAttentionForwardResult flash_attention_forward(
    const NDArray& q,
    const NDArray& k,
    const NDArray& v,
    const FlashAttentionConfig& config
) {
    if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4) {
        throw std::invalid_argument("flash_attention: Q, K, V must be 4D tensors [batch, heads, seq_len, head_dim]");
    }

    const auto& q_shape = q.shape();
    const auto& k_shape = k.shape();
    const auto& v_shape = v.shape();

    int64_t B = q_shape[0];
    int64_t H = q_shape[1];
    int64_t N_q = q_shape[2];
    int64_t d = q_shape[3];

    int64_t B_k = k_shape[0];
    int64_t H_k = k_shape[1];
    int64_t N_k = k_shape[2];
    int64_t d_k = k_shape[3];

    if (B != B_k || H != H_k || d != d_k) {
        throw std::invalid_argument("flash_attention: Q and K batch, head, and head_dim dimensions must match");
    }
    if (v_shape[0] != B || v_shape[1] != H || v_shape[2] != N_k || v_shape[3] != d) {
        throw std::invalid_argument("flash_attention: V dimensions must match [B, H, N_k, d]");
    }

    float scale = config.scale > 0.0f ? config.scale : (1.0f / std::sqrt(static_cast<float>(d)));
    bool is_causal = config.is_causal;
    float softcap = config.softcap;
    int64_t Br = std::max<int64_t>(16, config.block_r);
    int64_t Bc = std::max<int64_t>(16, config.block_c);

    auto out = NDArray::zeros({B, H, N_q, d}, DataType::Float32);
    auto lse = NDArray::zeros({B, H, N_q}, DataType::Float32);

    float* out_ptr = static_cast<float*>(out->raw_data());
    float* lse_ptr = static_cast<float*>(lse->raw_data());

    // Ensure inputs are contiguous float32
    auto q_c = q.astype(DataType::Float32, false)->ascontiguousarray();
    auto k_c = k.astype(DataType::Float32, false)->ascontiguousarray();
    auto v_c = v.astype(DataType::Float32, false)->ascontiguousarray();

    const float* q_ptr = static_cast<const float*>(q_c->raw_data());
    const float* k_ptr = static_cast<const float*>(k_c->raw_data());
    const float* v_ptr = static_cast<const float*>(v_c->raw_data());

    int64_t total_heads = B * H;

    // Parallelize across batch and heads
    auto worker = [&](int64_t head_start, int64_t head_end) {
        std::vector<float> tile_s(Br * Bc);
        std::vector<float> tile_p(Br * Bc);
        std::vector<float> row_m(Br);
        std::vector<float> row_l(Br);
        std::vector<float> row_o(Br * d);

        for (int64_t bh = head_start; bh < head_end; ++bh) {
            const float* q_bh = q_ptr + bh * (N_q * d);
            const float* k_bh = k_ptr + bh * (N_k * d);
            const float* v_bh = v_ptr + bh * (N_k * d);
            float* out_bh = out_ptr + bh * (N_q * d);
            float* lse_bh = lse_ptr + bh * N_q;

            // Outer loop over query blocks
            for (int64_t i = 0; i < N_q; i += Br) {
                int64_t curr_Br = std::min(Br, N_q - i);

                for (int64_t r = 0; r < curr_Br; ++r) {
                    row_m[r] = -std::numeric_limits<float>::infinity();
                    row_l[r] = 0.0f;
                    std::fill_n(row_o.data() + r * d, d, 0.0f);
                }

                // Inner loop over key/value blocks
                for (int64_t j = 0; j < N_k; j += Bc) {
                    if (is_causal && j > (i + curr_Br - 1)) {
                        break; // All subsequent key tiles are masked out by causality
                    }

                    int64_t curr_Bc = std::min(Bc, N_k - j);

                    // 1. Compute Tile Q_i @ K_j^T * scale
                    for (int64_t r = 0; r < curr_Br; ++r) {
                        int64_t qi_idx = (i + r) * d;
                        for (int64_t c = 0; c < curr_Bc; ++c) {
                            int64_t kj_idx = (j + c) * d;
                            float dot = 0.0f;
                            for (int64_t dim_idx = 0; dim_idx < d; ++dim_idx) {
                                dot += q_bh[qi_idx + dim_idx] * k_bh[kj_idx + dim_idx];
                            }
                            dot *= scale;

                            if (softcap > 0.0f) {
                                dot = softcap * std::tanh(dot / softcap);
                            }

                            if (is_causal && (j + c) > (i + r)) {
                                dot = -std::numeric_limits<float>::infinity();
                            }

                            tile_s[r * curr_Bc + c] = dot;
                        }
                    }

                    // 2. Online Softmax Update per row
                    for (int64_t r = 0; r < curr_Br; ++r) {
                        float tile_max = -std::numeric_limits<float>::infinity();
                        for (int64_t c = 0; c < curr_Bc; ++c) {
                            tile_max = std::max(tile_max, tile_s[r * curr_Bc + c]);
                        }

                        if (std::isinf(tile_max) && tile_max < 0.0f) {
                            continue; // All keys in this tile were masked
                        }

                        float m_prev = row_m[r];
                        float m_new = std::max(m_prev, tile_max);
                        float alpha = (m_prev == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(m_prev - m_new);

                        // Rescale existing output accumulator
                        for (int64_t dim_idx = 0; dim_idx < d; ++dim_idx) {
                            row_o[r * d + dim_idx] *= alpha;
                        }

                        float l_acc = alpha * row_l[r];

                        // Compute tile probabilities and accumulate to row_o
                        for (int64_t c = 0; c < curr_Bc; ++c) {
                            float s_val = tile_s[r * curr_Bc + c];
                            float p = (s_val == -std::numeric_limits<float>::infinity()) ? 0.0f : std::exp(s_val - m_new);
                            tile_p[r * curr_Bc + c] = p;
                            l_acc += p;

                            if (p > 0.0f) {
                                int64_t vj_idx = (j + c) * d;
                                for (int64_t dim_idx = 0; dim_idx < d; ++dim_idx) {
                                    row_o[r * d + dim_idx] += p * v_bh[vj_idx + dim_idx];
                                }
                            }
                        }

                        row_m[r] = m_new;
                        row_l[r] = l_acc;
                    }
                } // end j loop

                // Normalize output by l_i and write logsumexp
                for (int64_t r = 0; r < curr_Br; ++r) {
                    int64_t global_qi = i + r;
                    float l_val = row_l[r];
                    if (l_val > 0.0f) {
                        float inv_l = 1.0f / l_val;
                        for (int64_t dim_idx = 0; dim_idx < d; ++dim_idx) {
                            out_bh[global_qi * d + dim_idx] = row_o[r * d + dim_idx] * inv_l;
                        }
                        lse_bh[global_qi] = row_m[r] + std::log(l_val);
                    } else {
                        for (int64_t dim_idx = 0; dim_idx < d; ++dim_idx) {
                            out_bh[global_qi * d + dim_idx] = 0.0f;
                        }
                        lse_bh[global_qi] = -std::numeric_limits<float>::infinity();
                    }
                }
            } // end i loop
        }
    };

    unsigned int num_threads = std::min<unsigned int>(std::thread::hardware_concurrency(), total_heads);
    if (num_threads <= 1) {
        worker(0, total_heads);
    } else {
        std::vector<std::thread> threads;
        int64_t chunk = (total_heads + num_threads - 1) / num_threads;
        for (unsigned int t = 0; t < num_threads; ++t) {
            int64_t s = t * chunk;
            int64_t e = std::min(s + chunk, total_heads);
            if (s < e) {
                threads.emplace_back(worker, s, e);
            }
        }
        for (auto& th : threads) {
            th.join();
        }
    }

    return FlashAttentionForwardResult{out, lse};
}

FlashAttentionBackwardResult flash_attention_backward(
    const NDArray& grad_out,
    const NDArray& q,
    const NDArray& k,
    const NDArray& v,
    const NDArray& out,
    const NDArray& logsumexp,
    const FlashAttentionConfig& config
) {
    const auto& q_shape = q.shape();
    int64_t B = q_shape[0];
    int64_t H = q_shape[1];
    int64_t N_q = q_shape[2];
    int64_t d = q_shape[3];
    int64_t N_k = k.shape()[2];

    float scale = config.scale > 0.0f ? config.scale : (1.0f / std::sqrt(static_cast<float>(d)));
    bool is_causal = config.is_causal;

    auto grad_q = NDArray::zeros({B, H, N_q, d}, DataType::Float32);
    auto grad_k = NDArray::zeros({B, H, N_k, d}, DataType::Float32);
    auto grad_v = NDArray::zeros({B, H, N_k, d}, DataType::Float32);

    float* dq_ptr = static_cast<float*>(grad_q->raw_data());
    float* dk_ptr = static_cast<float*>(grad_k->raw_data());
    float* dv_ptr = static_cast<float*>(grad_v->raw_data());

    auto do_c = grad_out.astype(DataType::Float32, false)->ascontiguousarray();
    auto q_c = q.astype(DataType::Float32, false)->ascontiguousarray();
    auto k_c = k.astype(DataType::Float32, false)->ascontiguousarray();
    auto v_c = v.astype(DataType::Float32, false)->ascontiguousarray();
    auto o_c = out.astype(DataType::Float32, false)->ascontiguousarray();
    auto lse_c = logsumexp.astype(DataType::Float32, false)->ascontiguousarray();

    const float* do_ptr = static_cast<const float*>(do_c->raw_data());
    const float* q_ptr = static_cast<const float*>(q_c->raw_data());
    const float* k_ptr = static_cast<const float*>(k_c->raw_data());
    const float* v_ptr = static_cast<const float*>(v_c->raw_data());
    const float* o_ptr = static_cast<const float*>(o_c->raw_data());
    const float* lse_ptr = static_cast<const float*>(lse_c->raw_data());

    int64_t total_heads = B * H;

    for (int64_t bh = 0; bh < total_heads; ++bh) {
        const float* q_bh = q_ptr + bh * (N_q * d);
        const float* k_bh = k_ptr + bh * (N_k * d);
        const float* v_bh = v_ptr + bh * (N_k * d);
        const float* o_bh = o_ptr + bh * (N_q * d);
        const float* do_bh = do_ptr + bh * (N_q * d);
        const float* lse_bh = lse_ptr + bh * N_q;

        float* dq_bh = dq_ptr + bh * (N_q * d);
        float* dk_bh = dk_ptr + bh * (N_k * d);
        float* dv_bh = dv_ptr + bh * (N_k * d);

        // Precompute D_i = sum_k (do_i,k * o_i,k)
        std::vector<float> D(N_q, 0.0f);
        for (int64_t i = 0; i < N_q; ++i) {
            float sum = 0.0f;
            for (int64_t dim_idx = 0; dim_idx < d; ++dim_idx) {
                sum += do_bh[i * d + dim_idx] * o_bh[i * d + dim_idx];
            }
            D[i] = sum;
        }

        // Recompute P_ij and gradients
        for (int64_t i = 0; i < N_q; ++i) {
            float lse_val = lse_bh[i];
            float Di = D[i];

            for (int64_t j = 0; j < N_k; ++j) {
                if (is_causal && j > i) {
                    continue;
                }

                // S_ij = Q_i @ K_j * scale
                float s_ij = 0.0f;
                for (int64_t dim_idx = 0; dim_idx < d; ++dim_idx) {
                    s_ij += q_bh[i * d + dim_idx] * k_bh[j * d + dim_idx];
                }
                s_ij *= scale;

                float p_ij = std::exp(s_ij - lse_val);

                // dV_j += P_ij * dO_i
                for (int64_t dim_idx = 0; dim_idx < d; ++dim_idx) {
                    dv_bh[j * d + dim_idx] += p_ij * do_bh[i * d + dim_idx];
                }

                // dP_ij = dO_i @ V_j^T
                float dp_ij = 0.0f;
                for (int64_t dim_idx = 0; dim_idx < d; ++dim_idx) {
                    dp_ij += do_bh[i * d + dim_idx] * v_bh[j * d + dim_idx];
                }

                // dS_ij = P_ij * (dP_ij - D_i) * scale
                float ds_ij = p_ij * (dp_ij - Di) * scale;

                // dQ_i += dS_ij * K_j
                for (int64_t dim_idx = 0; dim_idx < d; ++dim_idx) {
                    dq_bh[i * d + dim_idx] += ds_ij * k_bh[j * d + dim_idx];
                    dk_bh[j * d + dim_idx] += ds_ij * q_bh[i * d + dim_idx];
                }
            }
        }
    }

    return FlashAttentionBackwardResult{grad_q, grad_k, grad_v};
}

} // namespace transformer
} // namespace openkl
