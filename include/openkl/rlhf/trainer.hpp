#pragma once

#include "openkl/compute/ndarray.hpp"
#include "openkl/rlhf/dpo.hpp"
#include "openkl/rlhf/gae.hpp"
#include "openkl/rlhf/ppo.hpp"
#include <memory>
#include <string>
#include <functional>

namespace openkl {
namespace rlhf {

// ============================================================================
// Phase 280: RLHF Pipeline Coordinator & Trainer Engine
// ============================================================================

struct RLHFConfig {
    float beta = 0.1f;                 // DPO / KL penalty coefficient
    float gamma = 0.99f;               // PPO discount factor
    float gae_lambda = 0.95f;          // GAE trace decay
    float clip_range = 0.2f;           // PPO surrogate clip range
    float vf_clip_range = 0.2f;        // PPO value clip range
    float vf_coef = 0.5f;              // Value loss weight
    float ent_coef = 0.01f;            // Entropy bonus weight
    float learning_rate = 1e-5f;
    int ppo_epochs = 4;
    int batch_size = 32;
    int mini_batch_size = 8;
    bool normalize_advantages = true;
};

class RLHFCoordinator {
public:
    RLHFCoordinator(const RLHFConfig& config = RLHFConfig{});

    const RLHFConfig& config() const noexcept { return config_; }
    RLHFConfig& config() noexcept { return config_; }

    // DPO step: given chosen and rejected prompt+completion pairs, evaluate loss and metrics
    DPOResult dpo_step(
        const NDArray& pi_chosen_logps,
        const NDArray& pi_rejected_logps,
        const NDArray& ref_chosen_logps,
        const NDArray& ref_rejected_logps,
        DPOLossType loss_type = DPOLossType::Sigmoid
    );

    // PPO rollout processing: compute GAE advantages and PPO objective
    struct PPORolloutResult {
        GAEResult gae;
        PPOResult ppo;
    };

    PPORolloutResult process_ppo_rollout(
        const NDArray& log_probs,
        const NDArray& old_log_probs,
        const NDArray& rewards,
        const NDArray& values,
        const NDArray* next_values = nullptr,
        const NDArray* dones = nullptr,
        const NDArray* mask = nullptr
    );

private:
    RLHFConfig config_;
};

} // namespace rlhf
} // namespace openkl
