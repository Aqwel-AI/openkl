#pragma once

#include "openkl/compute/ndarray.hpp"
#include <memory>
#include <string>
#include <vector>

namespace openkl {
namespace transformer {

// Phase 245: Speculative decoding verification output
struct SpeculativeResult {
    int64_t num_accepted = 0;              // Number of draft tokens accepted by target model (0..K)
    std::vector<int64_t> accepted_tokens;  // Tokens verified and accepted
    int64_t bonus_token = -1;              // Fresh token sampled from modified residual distribution
    double acceptance_rate = 0.0;          // num_accepted / total_draft_tokens
};

/**
 * Phase 245: Fused SwiGLU Feed-Forward Network Kernel.
 * Computes Y = (Linear_gate(X) * silu(Linear_up(X))) @ W_down.T + b_down
 * in a cache-blocked single memory pass without materializing intermediate gate/up buffers.
 *
 * @param x Input activations, shape [..., in_features]
 * @param w_gate Weight for gate projection, shape [hidden_dim, in_features]
 * @param w_up Weight for up projection, shape [hidden_dim, in_features]
 * @param w_down Weight for down projection, shape [out_features, hidden_dim]
 * @param b_down Optional bias for down projection, shape [out_features]
 * @return Output activations, shape [..., out_features]
 */
std::shared_ptr<NDArray> fused_swiglu(
    const NDArray& x,
    const NDArray& w_gate,
    const NDArray& w_up,
    const NDArray& w_down,
    const NDArray* b_down = nullptr
);

/**
 * Phase 245: Fused GeGLU Feed-Forward Network Kernel.
 * Computes Y = (Linear_gate(X) * gelu(Linear_up(X))) @ W_down.T + b_down
 *
 * @param x Input activations, shape [..., in_features]
 * @param w_gate Weight for gate projection, shape [hidden_dim, in_features]
 * @param w_up Weight for up projection, shape [hidden_dim, in_features]
 * @param w_down Weight for down projection, shape [out_features, hidden_dim]
 * @param b_down Optional bias for down projection, shape [out_features]
 * @return Output activations, shape [..., out_features]
 */
std::shared_ptr<NDArray> fused_geglu(
    const NDArray& x,
    const NDArray& w_gate,
    const NDArray& w_up,
    const NDArray& w_down,
    const NDArray* b_down = nullptr
);

/**
 * Phase 245: Vectorized Speculative Decoding Verification Kernel.
 * Evaluates target model logits for K candidate tokens proposed by draft model.
 * Performs parallel rejection sampling:
 * accepts token k with probability min(1, P(token_k) / Q(token_k)).
 *
 * @param target_logits Target model logits for positions [0..K], shape [K+1, vocab_size]
 * @param draft_tokens Proposed draft token IDs, length K
 * @param draft_probs Draft model probabilities for each token, length K
 * @param temperature Sampling temperature
 * @param random_seed Deterministic random seed (or <= 0 for hardware RNG)
 * @return SpeculativeResult with accepted tokens and newly sampled bonus token
 */
SpeculativeResult speculative_verify(
    const NDArray& target_logits,
    const std::vector<int64_t>& draft_tokens,
    const std::vector<double>& draft_probs,
    double temperature = 1.0,
    uint64_t random_seed = 0
);

} // namespace transformer
} // namespace openkl
