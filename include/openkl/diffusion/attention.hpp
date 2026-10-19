#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include "openkl/compute/ndarray.hpp"

namespace openkl {
namespace diffusion {

// ============================================================================
// Phase 268: Spatial Cross-Attention & adaLN-Zero Modulation
// ============================================================================

// Adaptive LayerNorm (adaLN) modulation:
// 1. Computes LayerNorm over last dimension D: hat{x} = (x - mean) / sqrt(var + eps)
// 2. Modulates: out = hat{x} * (1 + gamma) + beta
//
// Arguments:
// - x: input tokens [B, N, D]
// - gamma: scale parameter [B, D] or [B, 1, D]
// - beta: shift parameter [B, D] or [B, 1, D]
// - eps: numerical stability epsilon
std::shared_ptr<NDArray> adaln_modulate(const NDArray& x,
                                        const NDArray& gamma,
                                        const NDArray& beta,
                                        float eps = 1e-5f);

// Affine modulation for already normalized inputs:
// out = norm_x * (1 + gamma) + beta
std::shared_ptr<NDArray> adaln_scale_shift(const NDArray& norm_x,
                                           const NDArray& gamma,
                                           const NDArray& beta);

// Gated residual connection with scale alpha:
// out = x + alpha * branch_output
//
// Arguments:
// - x: input tokens [B, N, D]
// - branch_output: output of attention/MLP branch [B, N, D]
// - alpha: gate parameter [B, D] or [B, 1, D]
std::shared_ptr<NDArray> gated_residual(const NDArray& x,
                                        const NDArray& branch_output,
                                        const NDArray& alpha);

// Spatial Multi-Head Cross-Attention:
// Projects spatial query tokens against context key/value tokens (e.g. text embeddings)
//
// Arguments:
// - Q: spatial query tokens [B, L_q, D]
// - K: conditioning key tokens [B, L_k, D]
// - V: conditioning value tokens [B, L_k, D]
// - num_heads: number of attention heads (D must be divisible by num_heads)
// - scale: optional scale factor (default: 1.0 / sqrt(head_dim))
// - mask: optional additive attention mask [B, 1, L_q, L_k] or [B, num_heads, L_q, L_k]
//
// Returns:
// - output: [B, L_q, D]
std::shared_ptr<NDArray> spatial_cross_attention(const NDArray& Q,
                                                 const NDArray& K,
                                                 const NDArray& V,
                                                 int64_t num_heads,
                                                 float scale = -1.0f,
                                                 const NDArray* mask = nullptr);

// Spatial Multi-Head Self-Attention (convenience wrapper):
// Q = K = V = x
std::shared_ptr<NDArray> spatial_self_attention(const NDArray& x,
                                                int64_t num_heads,
                                                float scale = -1.0f,
                                                const NDArray* mask = nullptr);

} // namespace diffusion
} // namespace openkl
