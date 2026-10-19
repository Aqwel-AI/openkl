#pragma once

#include "openkl/compute/ndarray.hpp"
#include <memory>

namespace openkl {
namespace rlhf {

// ============================================================================
// Phase 278: Generalized Advantage Estimation (GAE-lambda)
// ============================================================================

struct GAEResult {
    std::shared_ptr<NDArray> advantages;     // [B, T] Advantage estimates \hat{A}_t
    std::shared_ptr<NDArray> returns;        // [B, T] Value function regression targets: \hat{A}_t + V(s_t)
    std::shared_ptr<NDArray> td_errors;      // [B, T] 1-step TD residual delta_t
};

/**
 * Compute Generalized Advantage Estimation (GAE-lambda):
 *   delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
 *   A_t = delta_t + gamma * lambda * (1 - done_t) * A_{t+1}
 *
 * @param rewards Rewards tensor [B, T]
 * @param values Value predictions V(s_t) [B, T]
 * @param next_values Final bootstrap value V(s_{T}) [B] or [B, 1]
 * @param dones Terminal flags [B, T] (1.0 if episode terminated at step t, 0.0 otherwise)
 * @param mask Optional valid token/step mask [B, T]
 * @param gamma Discount factor (default: 0.99)
 * @param lambda GAE trace decay parameter (default: 0.95)
 * @param normalize Whether to standardize advantages to zero-mean and unit-variance
 * @return GAEResult
 */
GAEResult compute_gae(
    const NDArray& rewards,
    const NDArray& values,
    const NDArray* next_values = nullptr,
    const NDArray* dones = nullptr,
    const NDArray* mask = nullptr,
    float gamma = 0.99f,
    float lambda = 0.95f,
    bool normalize = true
);

} // namespace rlhf
} // namespace openkl
