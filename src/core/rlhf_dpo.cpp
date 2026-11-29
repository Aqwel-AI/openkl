#include "openkl/rlhf/dpo.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <numeric>

namespace openkl {
namespace rlhf {

static inline float sigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + std::exp(-x));
    } else {
        float z = std::exp(x);
        return z / (1.0f + z);
    }
}

static inline float log_sigmoid(float x) {
    if (x >= 0.0f) {
        return -std::log1p(std::exp(-x));
    } else {
        return x - std::log1p(std::exp(x));
    }
}

DPOResult compute_dpo_loss(
    const NDArray& pi_chosen_logps,
    const NDArray& pi_rejected_logps,
    const NDArray& ref_chosen_logps,
    const NDArray& ref_rejected_logps,
    float beta,
    float label_smoothing,
    DPOLossType loss_type
) {
    int64_t B = pi_chosen_logps.size();
    if (pi_rejected_logps.size() != B || ref_chosen_logps.size() != B || ref_rejected_logps.size() != B) {
        throw std::invalid_argument("All log probability vectors must have matching length B");
    }

    auto loss = NDArray::create({B}, DataType::Float32);
    auto chosen_rewards = NDArray::create({B}, DataType::Float32);
    auto rejected_rewards = NDArray::create({B}, DataType::Float32);
    auto reward_margin = NDArray::create({B}, DataType::Float32);
    auto accuracy = NDArray::create({B}, DataType::Float32);

    const float* pi_cw = static_cast<const float*>(pi_chosen_logps.raw_data());
    const float* pi_cl = static_cast<const float*>(pi_rejected_logps.raw_data());
    const float* ref_cw = static_cast<const float*>(ref_chosen_logps.raw_data());
    const float* ref_cl = static_cast<const float*>(ref_rejected_logps.raw_data());

    float* loss_ptr = static_cast<float*>(loss->raw_data());
    float* cw_r_ptr = static_cast<float*>(chosen_rewards->raw_data());
    float* cl_r_ptr = static_cast<float*>(rejected_rewards->raw_data());
    float* margin_ptr = static_cast<float*>(reward_margin->raw_data());
    float* acc_ptr = static_cast<float*>(accuracy->raw_data());

    float sum_loss = 0.0f;
    float sum_acc = 0.0f;
    float sum_margin = 0.0f;

    for (int64_t b = 0; b < B; ++b) {
        float r_w = beta * (pi_cw[b] - ref_cw[b]);
        float r_l = beta * (pi_cl[b] - ref_cl[b]);
        float delta = r_w - r_l;

        float l_val = 0.0f;
        if (loss_type == DPOLossType::Sigmoid) {
            if (label_smoothing > 0.0f) {
                l_val = -((1.0f - label_smoothing) * log_sigmoid(delta) + label_smoothing * log_sigmoid(-delta));
            } else {
                l_val = -log_sigmoid(delta);
            }
        } else if (loss_type == DPOLossType::Hinge) {
            l_val = std::max(0.0f, 1.0f - delta);
        } else if (loss_type == DPOLossType::IPO) {
            float diff = delta - (1.0f / (2.0f * beta));
            l_val = diff * diff;
        } else { // KTO
            l_val = (1.0f - sigmoid(r_w)) + (1.0f - sigmoid(-r_l));
        }

        float acc = (delta > 0.0f) ? 1.0f : 0.0f;

        cw_r_ptr[b] = r_w;
        cl_r_ptr[b] = r_l;
        margin_ptr[b] = delta;
        acc_ptr[b] = acc;
        loss_ptr[b] = l_val;

        sum_loss += l_val;
        sum_acc += acc;
        sum_margin += delta;
    }

    DPOResult res;
    res.loss = loss;
    res.chosen_rewards = chosen_rewards;
    res.rejected_rewards = rejected_rewards;
    res.reward_margin = reward_margin;
    res.accuracy = accuracy;
    res.mean_loss = (B > 0) ? (sum_loss / static_cast<float>(B)) : 0.0f;
    res.mean_accuracy = (B > 0) ? (sum_acc / static_cast<float>(B)) : 0.0f;
    res.mean_reward_margin = (B > 0) ? (sum_margin / static_cast<float>(B)) : 0.0f;

    return res;
}

std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> dpo_loss_backward(
    const NDArray& pi_chosen_logps,
    const NDArray& pi_rejected_logps,
    const NDArray& ref_chosen_logps,
    const NDArray& ref_rejected_logps,
    float beta,
    float label_smoothing,
    DPOLossType loss_type
) {
    int64_t B = pi_chosen_logps.size();
    if (pi_rejected_logps.size() != B || ref_chosen_logps.size() != B || ref_rejected_logps.size() != B) {
        throw std::invalid_argument("All log probability vectors must have matching length B");
    }

    auto grad_chosen = NDArray::create({B}, DataType::Float32);
    auto grad_rejected = NDArray::create({B}, DataType::Float32);

    const float* pi_cw = static_cast<const float*>(pi_chosen_logps.raw_data());
    const float* pi_cl = static_cast<const float*>(pi_rejected_logps.raw_data());
    const float* ref_cw = static_cast<const float*>(ref_chosen_logps.raw_data());
    const float* ref_cl = static_cast<const float*>(ref_rejected_logps.raw_data());

    float* g_cw = static_cast<float*>(grad_chosen->raw_data());
    float* g_cl = static_cast<float*>(grad_rejected->raw_data());

    for (int64_t b = 0; b < B; ++b) {
        float r_w = beta * (pi_cw[b] - ref_cw[b]);
        float r_l = beta * (pi_cl[b] - ref_cl[b]);
        float delta = r_w - r_l;

        float dL_ddelta = 0.0f;
        if (loss_type == DPOLossType::Sigmoid) {
            float sig_neg_delta = sigmoid(-delta);
            if (label_smoothing > 0.0f) {
                float sig_delta = sigmoid(delta);
                dL_ddelta = -((1.0f - label_smoothing) * sig_neg_delta - label_smoothing * sig_delta);
            } else {
                dL_ddelta = -sig_neg_delta;
            }
            g_cw[b] = beta * dL_ddelta;
            g_cl[b] = -beta * dL_ddelta;
        } else if (loss_type == DPOLossType::Hinge) {
            dL_ddelta = (delta < 1.0f) ? -1.0f : 0.0f;
            g_cw[b] = beta * dL_ddelta;
            g_cl[b] = -beta * dL_ddelta;
        } else if (loss_type == DPOLossType::IPO) {
            dL_ddelta = 2.0f * (delta - (1.0f / (2.0f * beta)));
            g_cw[b] = beta * dL_ddelta;
            g_cl[b] = -beta * dL_ddelta;
        } else { // KTO
            float sig_w = sigmoid(r_w);
            float sig_l = sigmoid(-r_l);
            g_cw[b] = -beta * sig_w * (1.0f - sig_w);
            g_cl[b] = beta * sig_l * (1.0f - sig_l);
        }
    }

    return {grad_chosen, grad_rejected};
}

} // namespace rlhf
} // namespace openkl
