#pragma once

#include "openkl/compute/ndarray.hpp"
#include <memory>
#include <string>

namespace openkl {
namespace rlhf {

// ============================================================================
// Phase 277: Direct Preference Optimization (DPO) Loss & Reward Margins
// ============================================================================

enum class DPOLossType {
    Sigmoid,   // Standard DPO: -log sigma(beta * (log_ratio_w - log_ratio_l))
    Hinge,     // Hinge loss: max(0, 1 - beta * (log_ratio_w - log_ratio_l))
    IPO,       // Identity Preference Optimization: (log_ratio_w - log_ratio_l - 1/(2*beta))^2
    KTO        // Kahneman-Tversky Optimization
};

struct DPOResult {
    std::shared_ptr<NDArray> loss;              // Scalar or [B] DPO loss
    std::shared_ptr<NDArray> chosen_rewards;    // [B] beta * (pi_w - ref_w)
    std::shared_ptr<NDArray> rejected_rewards;  // [B] beta * (pi_l - ref_l)
    std::shared_ptr<NDArray> reward_margin;     // [B] chosen_rewards - rejected_rewards
    std::shared_ptr<NDArray> accuracy;          // [B] 1.0 if chosen > rejected else 0.0
    float mean_loss = 0.0f;
    float mean_accuracy = 0.0f;
    float mean_reward_margin = 0.0f;
};

/**
 * Compute fused DPO loss and implicit reward margins given log-probabilities.
 *
 * @param pi_chosen_logps Log probabilities of chosen sequence under policy [B]
 * @param pi_rejected_logps Log probabilities of rejected sequence under policy [B]
 * @param ref_chosen_logps Log probabilities of chosen sequence under reference [B]
 * @param ref_rejected_logps Log probabilities of rejected sequence under reference [B]
 * @param beta Temperature parameter controlling deviation from reference model (e.g. 0.1)
 * @param label_smoothing Optional label smoothing factor (default: 0.0)
 * @param loss_type Loss variant (Sigmoid, Hinge, IPO, KTO)
 * @return DPOResult
 */
DPOResult compute_dpo_loss(
    const NDArray& pi_chosen_logps,
    const NDArray& pi_rejected_logps,
    const NDArray& ref_chosen_logps,
    const NDArray& ref_rejected_logps,
    float beta = 0.1f,
    float label_smoothing = 0.0f,
    DPOLossType loss_type = DPOLossType::Sigmoid
);

/**
 * Compute backward gradients for policy log probabilities:
 * Returns pair (grad_pi_chosen, grad_pi_rejected).
 */
std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> dpo_loss_backward(
    const NDArray& pi_chosen_logps,
    const NDArray& pi_rejected_logps,
    const NDArray& ref_chosen_logps,
    const NDArray& ref_rejected_logps,
    float beta = 0.1f,
    float label_smoothing = 0.0f,
    DPOLossType loss_type = DPOLossType::Sigmoid
);

} // namespace rlhf
} // namespace openkl
