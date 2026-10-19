#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include "openkl/compute/ndarray.hpp"

namespace openkl {
namespace diffusion {

// Discrete Diffusion Variance Schedule Types
enum class ScheduleType {
    Linear,         // Standard linear beta schedule (Ho et al., DDPM)
    Cosine,         // Nichol & Dhariwal cosine schedule
    Sigmoid,        // Sigmoid interpolation schedule
    ScaledLinear    // Scaled linear schedule (Stable Diffusion / Latent Diffusion)
};

ScheduleType parse_schedule_type(const std::string& name);
std::string schedule_type_to_string(ScheduleType type);

// Precomputed Diffusion Variance Schedule Container
struct DiffusionSchedule {
    int64_t num_timesteps = 1000;
    std::shared_ptr<NDArray> betas;                          // [T]
    std::shared_ptr<NDArray> alphas;                         // [T] (1 - beta)
    std::shared_ptr<NDArray> alphas_cumprod;                 // [T] (\bar{\alpha}_t)
    std::shared_ptr<NDArray> alphas_cumprod_prev;            // [T] (\bar{\alpha}_{t-1})
    std::shared_ptr<NDArray> sqrt_alphas_cumprod;            // [T] (\sqrt{\bar{\alpha}_t})
    std::shared_ptr<NDArray> sqrt_one_minus_alphas_cumprod;  // [T] (\sqrt{1 - \bar{\alpha}_t})
    std::shared_ptr<NDArray> posterior_variance;             // [T] (\tilde{\beta}_t)

    float get_beta(int64_t t) const;
    float get_alpha(int64_t t) const;
    float get_alpha_cumprod(int64_t t) const;
    float get_alpha_cumprod_prev(int64_t t) const;
};

// Factory functions for noise schedules
DiffusionSchedule make_linear_schedule(int64_t num_timesteps = 1000,
                                       float beta_start = 1e-4f,
                                       float beta_end = 0.02f);

DiffusionSchedule make_cosine_schedule(int64_t num_timesteps = 1000,
                                       float s = 0.008f,
                                       float max_beta = 0.999f);

DiffusionSchedule make_sigmoid_schedule(int64_t num_timesteps = 1000,
                                        float start = -3.0f,
                                        float end = 3.0f,
                                        float tau = 1.0f);

DiffusionSchedule make_scaled_linear_schedule(int64_t num_timesteps = 1000,
                                              float beta_start = 0.00085f,
                                              float beta_end = 0.012f);

// ============================================================================
// Phase 267: Forward Diffusion & SDE / ODE Step Integrators
// ============================================================================

// Forward diffusion q_sample:
// x_t = sqrt(alpha_cumprod) * x_0 + sqrt(1 - alpha_cumprod) * noise
std::shared_ptr<NDArray> q_sample(const NDArray& x0,
                                  const NDArray& noise,
                                  float alpha_cumprod);

// Batched forward diffusion with per-sample alpha_cumprod:
// alphas_cumprod has shape [B] or [B, 1, ...]
std::shared_ptr<NDArray> q_sample_batched(const NDArray& x0,
                                          const NDArray& noise,
                                          const NDArray& alphas_cumprod);

// Stochastic DDPM step (Ancestral sampling):
// Predicts x_0, computes posterior mean and variance, and adds noise for t > 0
std::shared_ptr<NDArray> ddpm_step(const NDArray& x_t,
                                   const NDArray& eps_pred,
                                   int64_t t,
                                   const DiffusionSchedule& sched,
                                   const NDArray* noise = nullptr);

// Deterministic or stochastic DDIM step:
// eta = 0.0 gives deterministic ODE sampling (Song et al.)
std::shared_ptr<NDArray> ddim_step(const NDArray& x_t,
                                   const NDArray& eps_pred,
                                   float alpha_bar_t,
                                   float alpha_bar_prev,
                                   float eta = 0.0f,
                                   const NDArray* noise = nullptr);

// Classifier-Free Guidance (CFG) fused kernel:
// out = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
std::shared_ptr<NDArray> apply_cfg(const NDArray& eps_uncond,
                                   const NDArray& eps_cond,
                                   float guidance_scale);

} // namespace diffusion
} // namespace openkl
