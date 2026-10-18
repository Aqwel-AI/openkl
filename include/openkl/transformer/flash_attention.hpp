#pragma once

#include "openkl/compute/ndarray.hpp"
#include <memory>
#include <string>
#include <vector>

namespace openkl {
namespace transformer {

// Phase 241: Configuration for FlashAttention-2/3
struct FlashAttentionConfig {
    float scale = 0.0f;       // if <= 0, defaults to 1.0f / sqrt(head_dim)
    bool is_causal = false;   // causal triangular masking
    int64_t block_r = 32;     // query tile size
    int64_t block_c = 32;     // key/value tile size
    float dropout_p = 0.0f;   // dropout probability
    float softcap = 0.0f;     // optional logit softcapping (e.g., 50.0 for Gemma-2)
};

// Phase 241: Output and intermediate statistics for FlashAttention forward pass
struct FlashAttentionForwardResult {
    std::shared_ptr<NDArray> output;     // Shape: [B, H, N_q, d]
    std::shared_ptr<NDArray> logsumexp;  // Shape: [B, H, N_q], stores m_i + ln(l_i)
};

// Phase 241: Gradients for FlashAttention backward pass
struct FlashAttentionBackwardResult {
    std::shared_ptr<NDArray> grad_q;     // Shape: [B, H, N_q, d]
    std::shared_ptr<NDArray> grad_k;     // Shape: [B, H, N_k, d]
    std::shared_ptr<NDArray> grad_v;     // Shape: [B, H, N_k, d]
};

/**
 * Phase 241: Tiled Online-Softmax FlashAttention Forward Pass
 * Computes O = softmax(scale * Q @ K^T) @ V without materializing [N, N] attention matrix.
 *
 * @param q Query tensor of shape [B, H, N_q, d]
 * @param k Key tensor of shape [B, H, N_k, d]
 * @param v Value tensor of shape [B, H, N_k, d]
 * @param config Attention configuration
 * @return Forward result containing output and logsumexp
 */
FlashAttentionForwardResult flash_attention_forward(
    const NDArray& q,
    const NDArray& k,
    const NDArray& v,
    const FlashAttentionConfig& config = FlashAttentionConfig{}
);

/**
 * Phase 241: FlashAttention Backward Pass with Online Recomputation
 * Computes dQ, dK, dV from incoming grad_out without materializing [N, N] attention matrix.
 *
 * @param grad_out Incoming gradient w.r.t output, shape [B, H, N_q, d]
 * @param q Query tensor, shape [B, H, N_q, d]
 * @param k Key tensor, shape [B, H, N_k, d]
 * @param v Value tensor, shape [B, H, N_k, d]
 * @param out Forward output tensor, shape [B, H, N_q, d]
 * @param logsumexp Forward logsumexp statistics, shape [B, H, N_q]
 * @param config Attention configuration
 * @return Gradients for Q, K, and V
 */
FlashAttentionBackwardResult flash_attention_backward(
    const NDArray& grad_out,
    const NDArray& q,
    const NDArray& k,
    const NDArray& v,
    const NDArray& out,
    const NDArray& logsumexp,
    const FlashAttentionConfig& config = FlashAttentionConfig{}
);

} // namespace transformer
} // namespace openkl
