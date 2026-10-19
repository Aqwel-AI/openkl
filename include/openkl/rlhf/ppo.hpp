#pragma once

#include "openkl/compute/ndarray.hpp"
#include <memory>

namespace openkl {
namespace rlhf {

// ============================================================================
// Phase 279: Proximal Policy Optimization (PPO) Clipped Surrogate Loss
// ============================================================================

struct PPOResult {
    std::shared_ptr<NDArray> total_loss;       // Combined loss = policy_loss + vf_coef * vf_loss - ent_coef * entropy
    std::shared_ptr<NDArray> policy_loss;      // Clipped surrogate objective
    std::shared_ptr<NDArray> value_loss;       // Value function MSE (optionally clipped)
    std::shared_ptr<NDArray> entropy;          // Policy entropy bonus
    std::shared_ptr<NDArray> approx_kl;        // Approximate KL divergence: 0.5 * mean((log_ratio - 1)^2)
    std::shared_ptr<NDArray> clip_fraction;    // Fraction of tokens where clipping was active
    float mean_policy_loss = 0.0f;
    float mean_value_loss = 0.0f;
    float mean_entropy = 0.0f;
    float mean_approx_kl = 0.0f;
    float mean_clip_frac = 0.0f;
};

/**
 * Compute PPO Clipped Surrogate Loss:
 *   ratio = exp(log_prob - old_log_prob)
 *   surr1 = ratio * advantage
 *   surr2 = clamp(ratio, 1 - clip_range, 1 + clip_range) * advantage
 *   policy_loss = -min(surr1, surr2)
 *
 * @param log_probs Current policy log-probabilities [B, T]
 * @param old_log_probs Rollout policy log-probabilities [B, T]
 * @param advantages Advantage estimates [B, T]
 * @param values Current value predictions [B, T]
 * @param returns Empirical return targets [B, T]
 * @param old_values Rollout value predictions for value clipping [B, T] (optional)
 * @param mask Valid token mask [B, T] (optional)
 * @param clip_range PPO policy clipping parameter epsilon (default: 0.2)
 * @param vf_clip_range Value clipping parameter (default: 0.2, 0.0 to disable)
 * @param vf_coef Value loss coefficient (default: 0.5)
 * @param ent_coef Entropy bonus coefficient (default: 0.01)
 * @return PPOResult
 */
PPOResult compute_ppo_loss(
    const NDArray& log_probs,
    const NDArray& old_log_probs,
    const NDArray& advantages,
    const NDArray& values,
    const NDArray& returns,
    const NDArray* old_values = nullptr,
    const NDArray* mask = nullptr,
    float clip_range = 0.2f,
    float vf_clip_range = 0.2f,
    float vf_coef = 0.5f,
    float ent_coef = 0.01f
);

/**
 * Compute token-level or sequence-level KL divergence with reference model:
 *   kl = log_pi - log_ref
 * or k3 estimator: exp(log_ref - log_pi) - (log_ref - log_pi) - 1
 */
std::shared_ptr<NDArray> compute_kl_divergence(
    const NDArray& log_probs,
    const NDArray& ref_log_probs,
    const NDArray* mask = nullptr,
    bool use_k3_estimator = false
);

} // namespace rlhf
} // namespace openkl
