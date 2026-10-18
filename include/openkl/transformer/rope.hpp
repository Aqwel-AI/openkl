#pragma once

#include "openkl/compute/ndarray.hpp"
#include <memory>
#include <string>
#include <vector>

namespace openkl {
namespace transformer {

// Phase 242: Rotary Position Embedding (RoPE) and ALiBi context embeddings
struct RoPEFreqs {
    std::shared_ptr<NDArray> cos; // Shape: [max_seq_len, dim / 2]
    std::shared_ptr<NDArray> sin; // Shape: [max_seq_len, dim / 2]
};

/**
 * Phase 242: Precomputes cos and sin tables for Rotary Position Embeddings.
 * theta_k = base^(-2k / dim)
 *
 * @param max_seq_len Maximum sequence length
 * @param dim Head dimension (must be even)
 * @param base Frequency base constant (default: 10000.0)
 * @param scale Optional scaling factor
 */
RoPEFreqs compute_rope_freqs(
    int64_t max_seq_len,
    int64_t dim,
    double base = 10000.0,
    double scale = 1.0
);

/**
 * Phase 242: Applies Rotary Position Embeddings to Q or K tensors.
 *
 * Supports both standard split-half rotation (LLaMA, Mistral, Gemma)
 * and interleaved rotation (GPT-NeoX, Falcon).
 *
 * @param x Input tensor of shape [B, H, N, d] or [B, N, H, d]
 * @param cos Cosine table of shape [N, d/2] or [1, 1, N, d/2]
 * @param sin Sine table of shape [N, d/2] or [1, 1, N, d/2]
 * @param mode "split_half" or "interleaved"
 * @return Rotated tensor with identical shape and dtype
 */
std::shared_ptr<NDArray> apply_rotary_pos_emb(
    const NDArray& x,
    const NDArray& cos,
    const NDArray& sin,
    const std::string& mode = "split_half"
);

/**
 * Phase 242: Backward pass for Rotary Position Embeddings.
 * Computes dX from incoming grad_out via transposed rotation.
 */
std::shared_ptr<NDArray> rope_backward(
    const NDArray& grad_out,
    const NDArray& cos,
    const NDArray& sin,
    const std::string& mode = "split_half"
);

/**
 * Phase 242: Precomputes ALiBi (Attention with Linear Biases) head bias matrices.
 * Head slope: m_h = 2^(-8 * (h + 1) / num_heads)
 * Bias: B_{h, i, j} = -m_h * (i - j) for causal attention
 *
 * @param num_heads Number of attention heads
 * @param seq_len_q Query sequence length
 * @param seq_len_k Key sequence length
 * @param causal Whether to mask future tokens
 * @return Tensor of shape [num_heads, seq_len_q, seq_len_k]
 */
std::shared_ptr<NDArray> compute_alibi_bias(
    int64_t num_heads,
    int64_t seq_len_q,
    int64_t seq_len_k,
    bool causal = true
);

} // namespace transformer
} // namespace openkl
