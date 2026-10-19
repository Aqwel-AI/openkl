#include "openkl/rlhf/trainer.hpp"
#include <stdexcept>

namespace openkl {
namespace rlhf {

RLHFCoordinator::RLHFCoordinator(const RLHFConfig& config)
    : config_(config) {}

DPOResult RLHFCoordinator::dpo_step(
    const NDArray& pi_chosen_logps,
    const NDArray& pi_rejected_logps,
    const NDArray& ref_chosen_logps,
    const NDArray& ref_rejected_logps,
    DPOLossType loss_type
) {
    return compute_dpo_loss(
        pi_chosen_logps,
        pi_rejected_logps,
        ref_chosen_logps,
        ref_rejected_logps,
        config_.beta,
        0.0f,
        loss_type
    );
}

RLHFCoordinator::PPORolloutResult RLHFCoordinator::process_ppo_rollout(
    const NDArray& log_probs,
    const NDArray& old_log_probs,
    const NDArray& rewards,
    const NDArray& values,
    const NDArray* next_values,
    const NDArray* dones,
    const NDArray* mask
) {
    auto gae_res = compute_gae(
        rewards,
        values,
        next_values,
        dones,
        mask,
        config_.gamma,
        config_.gae_lambda,
        config_.normalize_advantages
    );

    auto ppo_res = compute_ppo_loss(
        log_probs,
        old_log_probs,
        *gae_res.advantages,
        values,
        *gae_res.returns,
        &values,
        mask,
        config_.clip_range,
        config_.vf_clip_range,
        config_.vf_coef,
        config_.ent_coef
    );

    return PPORolloutResult{gae_res, ppo_res};
}

} // namespace rlhf
} // namespace openkl
