#pragma once

#include "openkl/compute/ndarray.hpp"
#include <memory>
#include <vector>

namespace openkl {
namespace rlhf {

// ============================================================================
// Phase 276: Sequence Log-Likelihood & Logit Cross-Entropy with Masking
// ============================================================================

struct SequenceLogProbResult {
    std::shared_ptr<NDArray> token_log_probs; // [B, L] log pi(y_t | x, y_<t)
    std::shared_ptr<NDArray> sequence_log_prob;// [B] sum_t log pi(y_t) * mask_t
    std::shared_ptr<NDArray> sequence_lengths; // [B] count of active tokens per seq
    std::shared_ptr<NDArray> average_entropy;  // [B] mean per-token entropy
};

/**
 * Compute token log-probabilities and sequence cumulative log-probabilities
 * from unnormalized logits [B, L, V] and target token labels [B, L].
 *
 * @param logits Logits tensor of shape [B, L, V] (Float32)
 * @param targets Target token IDs of shape [B, L] (Int32 or Int64)
 * @param mask Optional binary attention/padding mask of shape [B, L] (Float32 or Int8)
 * @param label_smoothing Optional label smoothing epsilon (default: 0.0)
 * @return SequenceLogProbResult
 */
SequenceLogProbResult compute_sequence_log_probs(
    const NDArray& logits,
    const NDArray& targets,
    const NDArray* mask = nullptr,
    float label_smoothing = 0.0f
);

/**
 * Compute selective token masking cross-entropy loss:
 * Loss = - sum(log_prob * mask) / sum(mask)
 */
std::shared_ptr<NDArray> masked_cross_entropy_loss(
    const NDArray& logits,
    const NDArray& targets,
    const NDArray* mask = nullptr,
    float label_smoothing = 0.0f
);

/**
 * Compute per-token Shannon entropy of logits: H(p) = - sum(p * log p)
 * @param logits Shape [B, L, V]
 * @return Entropy tensor of shape [B, L]
 */
std::shared_ptr<NDArray> compute_token_entropy(const NDArray& logits);

} // namespace rlhf
} // namespace openkl
