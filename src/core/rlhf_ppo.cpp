#include "openkl/rlhf/ppo.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <numeric>

namespace openkl {
namespace rlhf {

PPOResult compute_ppo_loss(
    const NDArray& log_probs,
    const NDArray& old_log_probs,
    const NDArray& advantages,
    const NDArray& values,
    const NDArray& returns,
    const NDArray* old_values,
    const NDArray* mask,
    float clip_range,
    float vf_clip_range,
    float vf_coef,
    float ent_coef
) {
    int64_t total_elements = log_probs.size();
    if (old_log_probs.size() != total_elements ||
        advantages.size() != total_elements ||
        values.size() != total_elements ||
        returns.size() != total_elements) {
        throw std::invalid_argument("compute_ppo_loss: size mismatch among input tensors");
    }

    auto total_loss = NDArray::create(log_probs.shape(), DataType::Float32);
    auto policy_loss = NDArray::create(log_probs.shape(), DataType::Float32);
    auto value_loss = NDArray::create(log_probs.shape(), DataType::Float32);
    auto entropy = NDArray::create(log_probs.shape(), DataType::Float32);
    auto approx_kl = NDArray::create(log_probs.shape(), DataType::Float32);
    auto clip_fraction = NDArray::create(log_probs.shape(), DataType::Float32);

    const float* lp_ptr = static_cast<const float*>(log_probs.raw_data());
    const float* olp_ptr = static_cast<const float*>(old_log_probs.raw_data());
    const float* adv_ptr = static_cast<const float*>(advantages.raw_data());
    const float* val_ptr = static_cast<const float*>(values.raw_data());
    const float* ret_ptr = static_cast<const float*>(returns.raw_data());
    const float* oval_ptr = old_values ? static_cast<const float*>(old_values->raw_data()) : nullptr;
    const float* m_ptr = mask ? static_cast<const float*>(mask->raw_data()) : nullptr;

    float* tot_ptr = static_cast<float*>(total_loss->raw_data());
    float* pol_ptr = static_cast<float*>(policy_loss->raw_data());
    float* vf_ptr = static_cast<float*>(value_loss->raw_data());
    float* ent_ptr = static_cast<float*>(entropy->raw_data());
    float* kl_ptr = static_cast<float*>(approx_kl->raw_data());
    float* cf_ptr = static_cast<float*>(clip_fraction->raw_data());

    float sum_tot = 0.0f;
    float sum_pol = 0.0f;
    float sum_vf = 0.0f;
    float sum_ent = 0.0f;
    float sum_kl = 0.0f;
    float sum_cf = 0.0f;
    float valid_tokens = 0.0f;

    for (int64_t i = 0; i < total_elements; ++i) {
        float m = m_ptr ? m_ptr[i] : 1.0f;
        if (m <= 0.0f) {
            tot_ptr[i] = 0.0f;
            pol_ptr[i] = 0.0f;
            vf_ptr[i] = 0.0f;
            ent_ptr[i] = 0.0f;
            kl_ptr[i] = 0.0f;
            cf_ptr[i] = 0.0f;
            continue;
        }

        float lp = lp_ptr[i];
        float olp = olp_ptr[i];
        float adv = adv_ptr[i];
        float v = val_ptr[i];
        float ret = ret_ptr[i];

        // 1. Policy Loss (Clipped Surrogate)
        float log_ratio = lp - olp;
        float ratio = std::exp(log_ratio);
        float surr1 = ratio * adv;
        float clamped_ratio = std::clamp(ratio, 1.0f - clip_range, 1.0f + clip_range);
        float surr2 = clamped_ratio * adv;
        float p_loss = -std::min(surr1, surr2);

        // Clip indicator
        float is_clipped = (std::abs(ratio - 1.0f) > clip_range) ? 1.0f : 0.0f;

        // Approximate KL: (ratio - 1) - log(ratio)
        float kl = (ratio - 1.0f) - log_ratio;
        if (kl < 0.0f) kl = 0.0f; // Guard against numerical precision

        // 2. Value Function Loss
        float v_diff = v - ret;
        float vf_unclipped = 0.5f * v_diff * v_diff;
        float vf_l = vf_unclipped;

        if (oval_ptr && vf_clip_range > 0.0f) {
            float ov = oval_ptr[i];
            float v_clipped = std::clamp(v, ov - vf_clip_range, ov + vf_clip_range);
            float v_clip_diff = v_clipped - ret;
            float vf_clipped = 0.5f * v_clip_diff * v_clip_diff;
            vf_l = std::max(vf_unclipped, vf_clipped);
        }

        // 3. Approximate policy entropy: -lp
        float ent = -lp;

        // 4. Combined total loss
        float tot = p_loss + vf_coef * vf_l - ent_coef * ent;

        tot_ptr[i] = tot;
        pol_ptr[i] = p_loss;
        vf_ptr[i] = vf_l;
        ent_ptr[i] = ent;
        kl_ptr[i] = kl;
        cf_ptr[i] = is_clipped;

        sum_tot += tot;
        sum_pol += p_loss;
        sum_vf += vf_l;
        sum_ent += ent;
        sum_kl += kl;
        sum_cf += is_clipped;
        valid_tokens += 1.0f;
    }

    PPOResult res;
    res.total_loss = total_loss;
    res.policy_loss = policy_loss;
    res.value_loss = value_loss;
    res.entropy = entropy;
    res.approx_kl = approx_kl;
    res.clip_fraction = clip_fraction;

    float inv_tokens = (valid_tokens > 0.0f) ? (1.0f / valid_tokens) : 0.0f;
    res.mean_policy_loss = sum_pol * inv_tokens;
    res.mean_value_loss = sum_vf * inv_tokens;
    res.mean_entropy = sum_ent * inv_tokens;
    res.mean_approx_kl = sum_kl * inv_tokens;
    res.mean_clip_frac = sum_cf * inv_tokens;

    return res;
}

std::shared_ptr<NDArray> compute_kl_divergence(
    const NDArray& log_probs,
    const NDArray& ref_log_probs,
    const NDArray* mask,
    bool use_k3_estimator
) {
    if (log_probs.size() != ref_log_probs.size()) {
        throw std::invalid_argument("compute_kl_divergence: size mismatch");
    }

    auto kl_out = NDArray::create(log_probs.shape(), DataType::Float32);
    int64_t n = log_probs.size();

    const float* lp = static_cast<const float*>(log_probs.raw_data());
    const float* rlp = static_cast<const float*>(ref_log_probs.raw_data());
    const float* m = mask ? static_cast<const float*>(mask->raw_data()) : nullptr;
    float* out = static_cast<float*>(kl_out->raw_data());

    for (int64_t i = 0; i < n; ++i) {
        if (m && m[i] <= 0.0f) {
            out[i] = 0.0f;
            continue;
        }

        float log_pi = lp[i];
        float log_ref = rlp[i];

        if (use_k3_estimator) {
            // k3 estimator: exp(log_ref - log_pi) - (log_ref - log_pi) - 1
            float log_ratio = log_ref - log_pi;
            float val = std::exp(log_ratio) - log_ratio - 1.0f;
            out[i] = (val > 0.0f) ? val : 0.0f;
        } else {
            // Standard point-wise KL: log_pi - log_ref
            out[i] = log_pi - log_ref;
        }
    }

    return kl_out;
}

} // namespace rlhf
} // namespace openkl
