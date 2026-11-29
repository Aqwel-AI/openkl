#include "openkl/diffusion/pipeline.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace openkl {
namespace diffusion {

std::shared_ptr<NDArray> FlowMatchingSampler::sample(const NDArray& x_init,
                                                     int num_steps,
                                                     const ConditionedVelocityFn& velocity_fn,
                                                     float guidance_scale,
                                                     const NDArray* cond,
                                                     const NDArray* uncond,
                                                     const DiffusionStepCallback& callback,
                                                     float t_start,
                                                     float t_end) const {
    if (num_steps <= 0) {
        throw std::invalid_argument("FlowMatchingSampler::sample: num_steps must be > 0");
    }

    auto eval_velocity = [&](const NDArray& state, float t) -> std::shared_ptr<NDArray> {
        if (cond && uncond && guidance_scale != 1.0f) {
            auto v_uncond = velocity_fn(state, t, uncond);
            auto v_cond = velocity_fn(state, t, cond);
            return apply_cfg(*v_uncond, *v_cond, guidance_scale);
        } else if (cond) {
            return velocity_fn(state, t, cond);
        } else {
            return velocity_fn(state, t, nullptr);
        }
    };

    return flow_integrate(x_init, num_steps, eval_velocity, method_, t_start, t_end, callback);
}

std::shared_ptr<NDArray> DiffusionSampler::sample_ddim(const NDArray& x_init,
                                                       const std::vector<int64_t>& timesteps,
                                                       const DiffusionSchedule& sched,
                                                       const ConditionedEpsilonFn& eps_fn,
                                                       float guidance_scale,
                                                       const NDArray* cond,
                                                       const NDArray* uncond,
                                                       float eta,
                                                       const DiffusionStepCallback& callback) const {
    if (timesteps.empty()) {
        throw std::invalid_argument("DiffusionSampler::sample_ddim: timesteps cannot be empty");
    }

    auto current = NDArray::create(x_init.shape(), DataType::Float32);
    std::memcpy(current->raw_data(), x_init.raw_data(), x_init.nbytes());

    int64_t num_steps = static_cast<int64_t>(timesteps.size());
    for (int64_t i = 0; i < num_steps; ++i) {
        int64_t t = timesteps[i];
        int64_t t_prev = (i + 1 < num_steps) ? timesteps[i + 1] : -1;

        if (callback) {
            callback(static_cast<int>(i), static_cast<float>(t), *current);
        }

        std::shared_ptr<NDArray> eps;
        if (cond && uncond && guidance_scale != 1.0f) {
            auto eps_uncond = eps_fn(*current, t, uncond);
            auto eps_cond = eps_fn(*current, t, cond);
            eps = apply_cfg(*eps_uncond, *eps_cond, guidance_scale);
        } else if (cond) {
            eps = eps_fn(*current, t, cond);
        } else {
            eps = eps_fn(*current, t, nullptr);
        }

        float a_bar_t = sched.get_alpha_cumprod(t);
        float a_bar_prev = (t_prev >= 0) ? sched.get_alpha_cumprod(t_prev) : 1.0f;

        current = ddim_step(*current, *eps, a_bar_t, a_bar_prev, eta, nullptr);
    }

    if (callback) {
        callback(static_cast<int>(num_steps), 0.0f, *current);
    }

    return current;
}

std::shared_ptr<NDArray> DiffusionSampler::sample_ddpm(const NDArray& x_init,
                                                       const DiffusionSchedule& sched,
                                                       const ConditionedEpsilonFn& eps_fn,
                                                       float guidance_scale,
                                                       const NDArray* cond,
                                                       const NDArray* uncond,
                                                       const DiffusionStepCallback& callback) const {
    int64_t T = sched.num_timesteps;
    if (T <= 0) {
        throw std::invalid_argument("DiffusionSampler::sample_ddpm: schedule num_timesteps must be > 0");
    }

    auto current = NDArray::create(x_init.shape(), DataType::Float32);
    std::memcpy(current->raw_data(), x_init.raw_data(), x_init.nbytes());

    for (int64_t t = T - 1; t >= 0; --t) {
        int step = static_cast<int>(T - 1 - t);
        if (callback) {
            callback(step, static_cast<float>(t), *current);
        }

        std::shared_ptr<NDArray> eps;
        if (cond && uncond && guidance_scale != 1.0f) {
            auto eps_uncond = eps_fn(*current, t, uncond);
            auto eps_cond = eps_fn(*current, t, cond);
            eps = apply_cfg(*eps_uncond, *eps_cond, guidance_scale);
        } else if (cond) {
            eps = eps_fn(*current, t, cond);
        } else {
            eps = eps_fn(*current, t, nullptr);
        }

        current = ddpm_step(*current, *eps, t, sched, nullptr);
    }

    if (callback) {
        callback(static_cast<int>(T), 0.0f, *current);
    }

    return current;
}

} // namespace diffusion
} // namespace openkl
