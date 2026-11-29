#include "openkl/diffusion/schedules.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <algorithm>

namespace openkl {
namespace diffusion {

ScheduleType parse_schedule_type(const std::string& name) {
    std::string s = name;
    std::transform(s.begin(), s.end(), s.begin(), ::tolower);
    if (s == "linear") return ScheduleType::Linear;
    if (s == "cosine") return ScheduleType::Cosine;
    if (s == "sigmoid") return ScheduleType::Sigmoid;
    if (s == "scaled_linear" || s == "scaledlinear") return ScheduleType::ScaledLinear;
    throw std::invalid_argument("Unknown ScheduleType: " + name + " (supported: linear, cosine, sigmoid, scaled_linear)");
}

std::string schedule_type_to_string(ScheduleType type) {
    switch (type) {
        case ScheduleType::Linear: return "linear";
        case ScheduleType::Cosine: return "cosine";
        case ScheduleType::Sigmoid: return "sigmoid";
        case ScheduleType::ScaledLinear: return "scaled_linear";
    }
    return "unknown";
}

float DiffusionSchedule::get_beta(int64_t t) const {
    if (t < 0 || t >= num_timesteps) {
        throw std::out_of_range("DiffusionSchedule::get_beta: t out of range [0, " +
                                std::to_string(num_timesteps - 1) + "]");
    }
    return static_cast<const float*>(betas->raw_data())[t];
}

float DiffusionSchedule::get_alpha(int64_t t) const {
    if (t < 0 || t >= num_timesteps) {
        throw std::out_of_range("DiffusionSchedule::get_alpha: t out of range");
    }
    return static_cast<const float*>(alphas->raw_data())[t];
}

float DiffusionSchedule::get_alpha_cumprod(int64_t t) const {
    if (t < 0 || t >= num_timesteps) {
        throw std::out_of_range("DiffusionSchedule::get_alpha_cumprod: t out of range");
    }
    return static_cast<const float*>(alphas_cumprod->raw_data())[t];
}

float DiffusionSchedule::get_alpha_cumprod_prev(int64_t t) const {
    if (t < 0 || t >= num_timesteps) {
        throw std::out_of_range("DiffusionSchedule::get_alpha_cumprod_prev: t out of range");
    }
    return static_cast<const float*>(alphas_cumprod_prev->raw_data())[t];
}

static DiffusionSchedule finalize_schedule(int64_t T, const std::vector<float>& betas_vec) {
    DiffusionSchedule sched;
    sched.num_timesteps = T;
    sched.betas = NDArray::from_raw_data(betas_vec.data(), {T}, DataType::Float32);

    std::vector<float> alphas_vec(T);
    std::vector<float> alphas_cumprod_vec(T);
    std::vector<float> alphas_cumprod_prev_vec(T);
    std::vector<float> sqrt_alphas_cumprod_vec(T);
    std::vector<float> sqrt_one_minus_alphas_cumprod_vec(T);
    std::vector<float> posterior_var_vec(T);

    double cumprod = 1.0;
    for (int64_t t = 0; t < T; ++t) {
        float b = betas_vec[t];
        float a = 1.0f - b;
        alphas_vec[t] = a;

        double prev_cumprod = cumprod;
        cumprod *= static_cast<double>(a);

        alphas_cumprod_vec[t] = static_cast<float>(cumprod);
        alphas_cumprod_prev_vec[t] = static_cast<float>(prev_cumprod);
        sqrt_alphas_cumprod_vec[t] = std::sqrt(alphas_cumprod_vec[t]);
        sqrt_one_minus_alphas_cumprod_vec[t] = std::sqrt(std::max(0.0f, 1.0f - alphas_cumprod_vec[t]));

        if (t == 0) {
            posterior_var_vec[t] = 0.0f;
        } else {
            posterior_var_vec[t] = b * (1.0f - alphas_cumprod_prev_vec[t]) / (1.0f - alphas_cumprod_vec[t]);
        }
    }

    sched.alphas = NDArray::from_raw_data(alphas_vec.data(), {T}, DataType::Float32);
    sched.alphas_cumprod = NDArray::from_raw_data(alphas_cumprod_vec.data(), {T}, DataType::Float32);
    sched.alphas_cumprod_prev = NDArray::from_raw_data(alphas_cumprod_prev_vec.data(), {T}, DataType::Float32);
    sched.sqrt_alphas_cumprod = NDArray::from_raw_data(sqrt_alphas_cumprod_vec.data(), {T}, DataType::Float32);
    sched.sqrt_one_minus_alphas_cumprod = NDArray::from_raw_data(sqrt_one_minus_alphas_cumprod_vec.data(), {T}, DataType::Float32);
    sched.posterior_variance = NDArray::from_raw_data(posterior_var_vec.data(), {T}, DataType::Float32);

    return sched;
}

DiffusionSchedule make_linear_schedule(int64_t num_timesteps,
                                       float beta_start,
                                       float beta_end) {
    if (num_timesteps <= 1) {
        throw std::invalid_argument("make_linear_schedule: num_timesteps must be > 1");
    }
    std::vector<float> betas(num_timesteps);
    float step = (beta_end - beta_start) / static_cast<float>(num_timesteps - 1);
    for (int64_t t = 0; t < num_timesteps; ++t) {
        betas[t] = beta_start + static_cast<float>(t) * step;
    }
    return finalize_schedule(num_timesteps, betas);
}

DiffusionSchedule make_cosine_schedule(int64_t num_timesteps,
                                       float s,
                                       float max_beta) {
    if (num_timesteps <= 1) {
        throw std::invalid_argument("make_cosine_schedule: num_timesteps must be > 1");
    }
    const double pi = 3.14159265358979323846;
    auto f = [s, pi](double t_norm) -> double {
        double angle = ((t_norm + s) / (1.0 + s)) * (pi / 2.0);
        double c = std::cos(angle);
        return c * c;
    };

    double f0 = f(0.0);
    std::vector<float> betas(num_timesteps);
    for (int64_t t = 0; t < num_timesteps; ++t) {
        double t1 = static_cast<double>(t) / static_cast<double>(num_timesteps);
        double t2 = static_cast<double>(t + 1) / static_cast<double>(num_timesteps);
        double alpha_bar1 = f(t1) / f0;
        double alpha_bar2 = f(t2) / f0;
        double beta = 1.0 - (alpha_bar2 / alpha_bar1);
        betas[t] = static_cast<float>(std::clamp(beta, 0.0, static_cast<double>(max_beta)));
    }
    return finalize_schedule(num_timesteps, betas);
}

DiffusionSchedule make_sigmoid_schedule(int64_t num_timesteps,
                                        float start,
                                        float end,
                                        float tau) {
    if (num_timesteps <= 1) {
        throw std::invalid_argument("make_sigmoid_schedule: num_timesteps must be > 1");
    }
    std::vector<float> betas(num_timesteps);
    float step = (end - start) / static_cast<float>(num_timesteps - 1);
    float sig_min = 1.0f / (1.0f + std::exp(-start / tau));
    float sig_max = 1.0f / (1.0f + std::exp(-end / tau));

    float beta_min = 1e-4f;
    float beta_max = 0.02f;

    for (int64_t t = 0; t < num_timesteps; ++t) {
        float val = start + static_cast<float>(t) * step;
        float sig = 1.0f / (1.0f + std::exp(-val / tau));
        float norm_sig = (sig - sig_min) / (sig_max - sig_min);
        betas[t] = beta_min + norm_sig * (beta_max - beta_min);
    }
    return finalize_schedule(num_timesteps, betas);
}

DiffusionSchedule make_scaled_linear_schedule(int64_t num_timesteps,
                                              float beta_start,
                                              float beta_end) {
    if (num_timesteps <= 1) {
        throw std::invalid_argument("make_scaled_linear_schedule: num_timesteps must be > 1");
    }
    std::vector<float> betas(num_timesteps);
    float sqrt_start = std::sqrt(beta_start);
    float sqrt_end = std::sqrt(beta_end);
    float step = (sqrt_end - sqrt_start) / static_cast<float>(num_timesteps - 1);

    for (int64_t t = 0; t < num_timesteps; ++t) {
        float s = sqrt_start + static_cast<float>(t) * step;
        betas[t] = s * s;
    }
    return finalize_schedule(num_timesteps, betas);
}

std::shared_ptr<NDArray> q_sample(const NDArray& x0,
                                  const NDArray& noise,
                                  float alpha_cumprod) {
    if (x0.shape() != noise.shape()) {
        throw std::invalid_argument("q_sample: x0 and noise must have identical shapes");
    }
    auto out = NDArray::create(x0.shape(), DataType::Float32);
    int64_t total = x0.size();
    const float* p0 = static_cast<const float*>(x0.raw_data());
    const float* pn = static_cast<const float*>(noise.raw_data());
    float* pout = static_cast<float*>(out->raw_data());

    float c_x0 = std::sqrt(alpha_cumprod);
    float c_noise = std::sqrt(std::max(0.0f, 1.0f - alpha_cumprod));

    #pragma clang loop vectorize(enable)
    for (int64_t i = 0; i < total; ++i) {
        pout[i] = c_x0 * p0[i] + c_noise * pn[i];
    }
    return out;
}

std::shared_ptr<NDArray> q_sample_batched(const NDArray& x0,
                                          const NDArray& noise,
                                          const NDArray& alphas_cumprod) {
    if (x0.shape() != noise.shape()) {
        throw std::invalid_argument("q_sample_batched: x0 and noise must have identical shapes");
    }
    if (x0.ndim() < 1) {
        throw std::invalid_argument("q_sample_batched: x0 must have >= 1 dimensions");
    }
    int64_t B = x0.shape()[0];
    if (alphas_cumprod.size() != B) {
        throw std::invalid_argument("q_sample_batched: alphas_cumprod size must match batch size B");
    }

    auto out = NDArray::create(x0.shape(), DataType::Float32);
    int64_t total = x0.size();
    int64_t per_batch = total / B;

    const float* p0 = static_cast<const float*>(x0.raw_data());
    const float* pn = static_cast<const float*>(noise.raw_data());
    const float* pa = static_cast<const float*>(alphas_cumprod.raw_data());
    float* pout = static_cast<float*>(out->raw_data());

    for (int64_t b = 0; b < B; ++b) {
        float ac = pa[b];
        float c_x0 = std::sqrt(ac);
        float c_noise = std::sqrt(std::max(0.0f, 1.0f - ac));
        int64_t offset = b * per_batch;

        #pragma clang loop vectorize(enable)
        for (int64_t i = 0; i < per_batch; ++i) {
            pout[offset + i] = c_x0 * p0[offset + i] + c_noise * pn[offset + i];
        }
    }
    return out;
}

std::shared_ptr<NDArray> ddpm_step(const NDArray& x_t,
                                   const NDArray& eps_pred,
                                   int64_t t,
                                   const DiffusionSchedule& sched,
                                   const NDArray* noise) {
    if (x_t.shape() != eps_pred.shape()) {
        throw std::invalid_argument("ddpm_step: x_t and eps_pred must have identical shapes");
    }
    if (noise && noise->shape() != x_t.shape()) {
        throw std::invalid_argument("ddpm_step: noise shape must match x_t");
    }

    float b_t = sched.get_beta(t);
    float a_t = sched.get_alpha(t);
    float a_bar_t = sched.get_alpha_cumprod(t);
    float a_bar_prev = sched.get_alpha_cumprod_prev(t);

    float sqrt_a_bar_t = std::sqrt(a_bar_t);
    float sqrt_one_minus_a_bar_t = std::sqrt(std::max(0.0f, 1.0f - a_bar_t));

    // Coefficients:
    // x0_pred = (x_t - sqrt(1 - a_bar_t) * eps_pred) / sqrt(a_bar_t)
    // mean_t = (sqrt(a_bar_prev) * b_t / (1 - a_bar_t)) * x0_pred + (sqrt(a_t) * (1 - a_bar_prev) / (1 - a_bar_t)) * x_t
    // Simplify: mean_t = c_x * x_t - c_eps * eps_pred
    // c_x = 1.0 / sqrt(a_t)
    // c_eps = b_t / (sqrt(a_t) * sqrt_one_minus_a_bar_t)
    float sqrt_a_t = std::sqrt(a_t);
    float c_x = 1.0f / sqrt_a_t;
    float c_eps = b_t / (sqrt_a_t * sqrt_one_minus_a_bar_t);

    float sigma_t = (t > 0) ? std::sqrt(std::max(0.0f, b_t * (1.0f - a_bar_prev) / (1.0f - a_bar_t))) : 0.0f;

    auto out = NDArray::create(x_t.shape(), DataType::Float32);
    int64_t total = x_t.size();
    const float* px = static_cast<const float*>(x_t.raw_data());
    const float* pe = static_cast<const float*>(eps_pred.raw_data());
    const float* pn = noise ? static_cast<const float*>(noise->raw_data()) : nullptr;
    float* pout = static_cast<float*>(out->raw_data());

    if (t > 0 && pn) {
        #pragma clang loop vectorize(enable)
        for (int64_t i = 0; i < total; ++i) {
            float mean = c_x * px[i] - c_eps * pe[i];
            pout[i] = mean + sigma_t * pn[i];
        }
    } else {
        #pragma clang loop vectorize(enable)
        for (int64_t i = 0; i < total; ++i) {
            pout[i] = c_x * px[i] - c_eps * pe[i];
        }
    }
    return out;
}

std::shared_ptr<NDArray> ddim_step(const NDArray& x_t,
                                   const NDArray& eps_pred,
                                   float alpha_bar_t,
                                   float alpha_bar_prev,
                                   float eta,
                                   const NDArray* noise) {
    if (x_t.shape() != eps_pred.shape()) {
        throw std::invalid_argument("ddim_step: x_t and eps_pred must have identical shapes");
    }
    if (noise && noise->shape() != x_t.shape()) {
        throw std::invalid_argument("ddim_step: noise shape must match x_t");
    }

    float sqrt_a_bar_t = std::sqrt(alpha_bar_t);
    float sqrt_one_minus_a_bar_t = std::sqrt(std::max(0.0f, 1.0f - alpha_bar_t));
    float sqrt_a_bar_prev = std::sqrt(alpha_bar_prev);

    // sigma_t = eta * sqrt((1 - a_bar_prev) / (1 - a_bar_t) * (1 - a_bar_t / a_bar_prev))
    float sigma_t = 0.0f;
    if (eta > 0.0f && alpha_bar_t < alpha_bar_prev) {
        float var = ((1.0f - alpha_bar_prev) / (1.0f - alpha_bar_t)) * (1.0f - alpha_bar_t / alpha_bar_prev);
        sigma_t = eta * std::sqrt(std::max(0.0f, var));
    }

    // Direction pointing to x_t:
    // dir = sqrt(max(0, 1 - a_bar_prev - sigma_t^2)) * eps_pred
    float dir_coeff = std::sqrt(std::max(0.0f, 1.0f - alpha_bar_prev - sigma_t * sigma_t));

    // x0_pred coeff for x_t: 1.0 / sqrt_a_bar_t
    // x0_pred coeff for eps: - sqrt_one_minus_a_bar_t / sqrt_a_bar_t
    // x_prev = sqrt_a_bar_prev * x0_pred + dir + sigma_t * noise
    // Combine coefficients of x_t and eps_pred:
    float c_x = sqrt_a_bar_prev / sqrt_a_bar_t;
    float c_eps = dir_coeff - (sqrt_a_bar_prev * sqrt_one_minus_a_bar_t / sqrt_a_bar_t);

    auto out = NDArray::create(x_t.shape(), DataType::Float32);
    int64_t total = x_t.size();
    const float* px = static_cast<const float*>(x_t.raw_data());
    const float* pe = static_cast<const float*>(eps_pred.raw_data());
    const float* pn = noise ? static_cast<const float*>(noise->raw_data()) : nullptr;
    float* pout = static_cast<float*>(out->raw_data());

    if (sigma_t > 0.0f && pn) {
        #pragma clang loop vectorize(enable)
        for (int64_t i = 0; i < total; ++i) {
            pout[i] = c_x * px[i] + c_eps * pe[i] + sigma_t * pn[i];
        }
    } else {
        #pragma clang loop vectorize(enable)
        for (int64_t i = 0; i < total; ++i) {
            pout[i] = c_x * px[i] + c_eps * pe[i];
        }
    }
    return out;
}

std::shared_ptr<NDArray> apply_cfg(const NDArray& eps_uncond,
                                   const NDArray& eps_cond,
                                   float guidance_scale) {
    if (eps_uncond.shape() != eps_cond.shape()) {
        throw std::invalid_argument("apply_cfg: eps_uncond and eps_cond must have identical shapes");
    }
    auto out = NDArray::create(eps_uncond.shape(), DataType::Float32);
    int64_t total = eps_uncond.size();
    const float* pu = static_cast<const float*>(eps_uncond.raw_data());
    const float* pc = static_cast<const float*>(eps_cond.raw_data());
    float* pout = static_cast<float*>(out->raw_data());

    #pragma clang loop vectorize(enable)
    for (int64_t i = 0; i < total; ++i) {
        pout[i] = pu[i] + guidance_scale * (pc[i] - pu[i]);
    }
    return out;
}

} // namespace diffusion
} // namespace openkl
