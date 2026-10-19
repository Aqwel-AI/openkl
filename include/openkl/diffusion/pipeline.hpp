#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include <functional>
#include "openkl/compute/ndarray.hpp"
#include "openkl/diffusion/flow_matching.hpp"
#include "openkl/diffusion/schedules.hpp"

namespace openkl {
namespace diffusion {

// ============================================================================
// Phase 270: High-Level DiffusionPipeline & Samplers
// ============================================================================

// Progress inspection callback: (step index, normalized time / timestep, current latent)
using DiffusionStepCallback = std::function<void(int step, float t, const NDArray& latent)>;

// Velocity prediction function taking: (latent x_t, time t in [0, 1], optional condition context)
using ConditionedVelocityFn = std::function<std::shared_ptr<NDArray>(const NDArray& x,
                                                                    float t,
                                                                    const NDArray* cond)>;

// Noise (epsilon) prediction function taking: (latent x_t, integer timestep t in [0, T-1], optional condition context)
using ConditionedEpsilonFn = std::function<std::shared_ptr<NDArray>(const NDArray& x,
                                                                   int64_t t,
                                                                   const NDArray* cond)>;

// Flow Matching Continuous ODE Sampler Engine
class FlowMatchingSampler {
public:
    explicit FlowMatchingSampler(ODESolverMethod method = ODESolverMethod::Midpoint)
        : method_(method) {}

    ODESolverMethod method() const { return method_; }
    void set_method(ODESolverMethod method) { method_ = method; }

    // Generative sampling trajectory from initial noise x_0 to data x_1:
    // Applies Classifier-Free Guidance (CFG) when cond and uncond are provided and guidance_scale > 1.0:
    //   v = v_uncond + guidance_scale * (v_cond - v_uncond)
    std::shared_ptr<NDArray> sample(const NDArray& x_init,
                                    int num_steps,
                                    const ConditionedVelocityFn& velocity_fn,
                                    float guidance_scale = 1.0f,
                                    const NDArray* cond = nullptr,
                                    const NDArray* uncond = nullptr,
                                    const DiffusionStepCallback& callback = nullptr,
                                    float t_start = 0.0f,
                                    float t_end = 1.0f) const;

private:
    ODESolverMethod method_;
};

// Discrete SDE / ODE Diffusion Sampler Engine (DDIM / DDPM)
class DiffusionSampler {
public:
    // DDIM Generative Sampling Loop:
    // Strided timesteps (e.g. 50 steps from 1000) with deterministic ODE (eta = 0.0) or stochastic SDE
    std::shared_ptr<NDArray> sample_ddim(const NDArray& x_init,
                                         const std::vector<int64_t>& timesteps,
                                         const DiffusionSchedule& sched,
                                         const ConditionedEpsilonFn& eps_fn,
                                         float guidance_scale = 1.0f,
                                         const NDArray* cond = nullptr,
                                         const NDArray* uncond = nullptr,
                                         float eta = 0.0f,
                                         const DiffusionStepCallback& callback = nullptr) const;

    // DDPM Full Ancestral Sampling Loop (1000 down to 0)
    std::shared_ptr<NDArray> sample_ddpm(const NDArray& x_init,
                                         const DiffusionSchedule& sched,
                                         const ConditionedEpsilonFn& eps_fn,
                                         float guidance_scale = 1.0f,
                                         const NDArray* cond = nullptr,
                                         const NDArray* uncond = nullptr,
                                         const DiffusionStepCallback& callback = nullptr) const;
};

// High-Level Diffusion Pipeline Configuration
struct DiffusionPipelineConfig {
    int64_t height = 32;
    int64_t width = 32;
    int64_t channels = 3;
    int64_t patch_size = 2;
    int64_t num_inference_steps = 20;
    float guidance_scale = 1.0f;
    std::string scheduler_type = "flow_matching"; // "flow_matching", "ddim", "ddpm"
    std::string ode_method = "midpoint";          // "euler", "midpoint", "heun", "rk4"
    float eta = 0.0f;                             // for DDIM
};

} // namespace diffusion
} // namespace openkl
