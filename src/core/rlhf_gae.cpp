#include "openkl/rlhf/gae.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <numeric>

namespace openkl {
namespace rlhf {

GAEResult compute_gae(
    const NDArray& rewards,
    const NDArray& values,
    const NDArray* next_values,
    const NDArray* dones,
    const NDArray* mask,
    float gamma,
    float lambda,
    bool normalize
) {
    if (rewards.ndim() != 2 || values.ndim() != 2) {
        throw std::invalid_argument("compute_gae expects 2D rewards and values [B, T]");
    }
    int64_t B = rewards.shape()[0];
    int64_t T = rewards.shape()[1];
    if (values.shape()[0] != B || values.shape()[1] != T) {
        throw std::invalid_argument("values shape [B, T] must match rewards shape");
    }

    auto advantages = NDArray::create({B, T}, DataType::Float32);
    auto returns = NDArray::create({B, T}, DataType::Float32);
    auto td_errors = NDArray::create({B, T}, DataType::Float32);

    const float* r_ptr = static_cast<const float*>(rewards.raw_data());
    const float* v_ptr = static_cast<const float*>(values.raw_data());
    const float* nv_ptr = next_values ? static_cast<const float*>(next_values->raw_data()) : nullptr;
    const float* d_ptr = dones ? static_cast<const float*>(dones->raw_data()) : nullptr;
    const float* m_ptr = mask ? static_cast<const float*>(mask->raw_data()) : nullptr;

    float* adv_ptr = static_cast<float*>(advantages->raw_data());
    float* ret_ptr = static_cast<float*>(returns->raw_data());
    float* td_ptr = static_cast<float*>(td_errors->raw_data());

    float gae_factor = gamma * lambda;

    for (int64_t b = 0; b < B; ++b) {
        int64_t b_offset = b * T;
        float last_gae = 0.0f;
        float next_val = nv_ptr ? nv_ptr[b] : 0.0f;

        for (int64_t t = T - 1; t >= 0; --t) {
            int64_t idx = b_offset + t;
            float r_t = r_ptr[idx];
            float v_t = v_ptr[idx];
            float done_t = d_ptr ? d_ptr[idx] : 0.0f;
            float mask_t = m_ptr ? m_ptr[idx] : 1.0f;

            float not_done = 1.0f - done_t;
            float delta = r_t + gamma * next_val * not_done - v_t;
            float a_t = delta + gae_factor * not_done * last_gae;

            if (mask_t <= 0.0f) {
                a_t = 0.0f;
                delta = 0.0f;
            }

            td_ptr[idx] = delta;
            adv_ptr[idx] = a_t;
            ret_ptr[idx] = a_t + v_t;

            last_gae = a_t;
            next_val = v_t;
        }
    }

    if (normalize) {
        // Standardize advantages across valid tokens
        double sum_adv = 0.0;
        double sum_sq = 0.0;
        int64_t count = 0;

        for (int64_t i = 0; i < B * T; ++i) {
            float m = m_ptr ? m_ptr[i] : 1.0f;
            if (m > 0.0f) {
                float a = adv_ptr[i];
                sum_adv += a;
                sum_sq += a * a;
                count++;
            }
        }

        if (count > 1) {
            double mean = sum_adv / count;
            double variance = (sum_sq / count) - (mean * mean);
            double std_dev = std::sqrt(std::max(1e-8, variance));
            float inv_std = static_cast<float>(1.0 / std_dev);
            float f_mean = static_cast<float>(mean);

            for (int64_t i = 0; i < B * T; ++i) {
                float m = m_ptr ? m_ptr[i] : 1.0f;
                if (m > 0.0f) {
                    adv_ptr[i] = (adv_ptr[i] - f_mean) * inv_std;
                } else {
                    adv_ptr[i] = 0.0f;
                }
            }
        }
    }

    return GAEResult{advantages, returns, td_errors};
}

} // namespace rlhf
} // namespace openkl
