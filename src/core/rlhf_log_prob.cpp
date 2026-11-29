#include "openkl/rlhf/log_prob.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <numeric>
#include <limits>

namespace openkl {
namespace rlhf {

SequenceLogProbResult compute_sequence_log_probs(
    const NDArray& logits,
    const NDArray& targets,
    const NDArray* mask,
    float label_smoothing
) {
    if (logits.ndim() != 3) {
        throw std::invalid_argument("compute_sequence_log_probs expects 3D logits [B, L, V]");
    }
    if (targets.ndim() != 2) {
        throw std::invalid_argument("compute_sequence_log_probs expects 2D targets [B, L]");
    }

    int64_t B = logits.shape()[0];
    int64_t L = logits.shape()[1];
    int64_t V = logits.shape()[2];

    if (targets.shape()[0] != B || targets.shape()[1] != L) {
        throw std::invalid_argument("targets shape [B, L] must match logits batch and sequence dimensions");
    }

    if (mask) {
        if (mask->ndim() != 2 || mask->shape()[0] != B || mask->shape()[1] != L) {
            throw std::invalid_argument("mask shape [B, L] must match targets");
        }
    }

    auto token_log_probs = NDArray::create({B, L}, DataType::Float32);
    auto sequence_log_prob = NDArray::create({B}, DataType::Float32);
    auto sequence_lengths = NDArray::create({B}, DataType::Float32);
    auto average_entropy = NDArray::create({B}, DataType::Float32);

    float* tlp_ptr = static_cast<float*>(token_log_probs->raw_data());
    float* slp_ptr = static_cast<float*>(sequence_log_prob->raw_data());
    float* len_ptr = static_cast<float*>(sequence_lengths->raw_data());
    float* ent_ptr = static_cast<float*>(average_entropy->raw_data());

    std::fill(slp_ptr, slp_ptr + B, 0.0f);
    std::fill(len_ptr, len_ptr + B, 0.0f);
    std::fill(ent_ptr, ent_ptr + B, 0.0f);

    const float* logits_data = static_cast<const float*>(logits.raw_data());
    const void* targets_data = targets.raw_data();
    const void* mask_data = mask ? mask->raw_data() : nullptr;

    auto get_target = [&](int64_t idx) -> int64_t {
        if (targets.dtype() == DataType::Int32) {
            return static_cast<const int32_t*>(targets_data)[idx];
        } else if (targets.dtype() == DataType::Int64) {
            return static_cast<const int64_t*>(targets_data)[idx];
        } else {
            return static_cast<int64_t>(static_cast<const float*>(targets_data)[idx]);
        }
    };

    auto get_mask = [&](int64_t idx) -> float {
        if (!mask_data) return 1.0f;
        if (mask->dtype() == DataType::Float32) {
            return static_cast<const float*>(mask_data)[idx];
        } else if (mask->dtype() == DataType::Int8) {
            return static_cast<float>(static_cast<const int8_t*>(mask_data)[idx]);
        } else if (mask->dtype() == DataType::UInt8) {
            return static_cast<float>(static_cast<const uint8_t*>(mask_data)[idx]);
        } else {
            return static_cast<float>(static_cast<const int32_t*>(mask_data)[idx]);
        }
    };

    for (int64_t b = 0; b < B; ++b) {
        float seq_sum = 0.0f;
        float seq_len = 0.0f;
        float seq_ent = 0.0f;

        for (int64_t l = 0; l < L; ++l) {
            int64_t bl_idx = b * L + l;
            const float* row = logits_data + (b * L + l) * V;
            int64_t target_tok = get_target(bl_idx);
            float m_val = get_mask(bl_idx);

            // Numerically stable Log-Sum-Exp
            float max_val = row[0];
            for (int64_t v = 1; v < V; ++v) {
                if (row[v] > max_val) max_val = row[v];
            }

            float sum_exp = 0.0f;
            for (int64_t v = 0; v < V; ++v) {
                sum_exp += std::exp(row[v] - max_val);
            }
            float log_sum_exp = max_val + std::log(sum_exp);

            float target_logit = (target_tok >= 0 && target_tok < V) ? row[target_tok] : max_val;
            float log_prob = target_logit - log_sum_exp;

            if (label_smoothing > 0.0f) {
                float mean_log_prob = 0.0f;
                for (int64_t v = 0; v < V; ++v) {
                    mean_log_prob += (row[v] - log_sum_exp);
                }
                mean_log_prob /= static_cast<float>(V);
                log_prob = (1.0f - label_smoothing) * log_prob + label_smoothing * mean_log_prob;
            }

            // Token entropy: H = - sum p * (z - lse) = lse - sum p * z
            float entropy = 0.0f;
            float inv_sum_exp = 1.0f / sum_exp;
            for (int64_t v = 0; v < V; ++v) {
                float p_v = std::exp(row[v] - max_val) * inv_sum_exp;
                if (p_v > 1e-9f) {
                    entropy -= p_v * (row[v] - log_sum_exp);
                }
            }

            tlp_ptr[bl_idx] = log_prob;

            if (m_val > 0.0f) {
                seq_sum += log_prob * m_val;
                seq_len += m_val;
                seq_ent += entropy * m_val;
            }
        }

        slp_ptr[b] = seq_sum;
        len_ptr[b] = seq_len;
        ent_ptr[b] = (seq_len > 0.0f) ? (seq_ent / seq_len) : 0.0f;
    }

    return SequenceLogProbResult{
        token_log_probs,
        sequence_log_prob,
        sequence_lengths,
        average_entropy
    };
}

std::shared_ptr<NDArray> masked_cross_entropy_loss(
    const NDArray& logits,
    const NDArray& targets,
    const NDArray* mask,
    float label_smoothing
) {
    auto res = compute_sequence_log_probs(logits, targets, mask, label_smoothing);
    const float* slp = static_cast<const float*>(res.sequence_log_prob->raw_data());
    const float* lens = static_cast<const float*>(res.sequence_lengths->raw_data());
    int64_t B = logits.shape()[0];

    float total_loss = 0.0f;
    float total_tokens = 0.0f;
    for (int64_t b = 0; b < B; ++b) {
        total_loss -= slp[b];
        total_tokens += lens[b];
    }

    float mean_loss = (total_tokens > 0.0f) ? (total_loss / total_tokens) : 0.0f;
    auto loss_out = NDArray::create({1}, DataType::Float32);
    static_cast<float*>(loss_out->raw_data())[0] = mean_loss;
    return loss_out;
}

std::shared_ptr<NDArray> compute_token_entropy(const NDArray& logits) {
    if (logits.ndim() != 3) {
        throw std::invalid_argument("compute_token_entropy expects 3D logits [B, L, V]");
    }
    int64_t B = logits.shape()[0];
    int64_t L = logits.shape()[1];
    int64_t V = logits.shape()[2];

    auto entropy = NDArray::create({B, L}, DataType::Float32);
    float* ent_ptr = static_cast<float*>(entropy->raw_data());
    const float* logits_data = static_cast<const float*>(logits.raw_data());

    for (int64_t bl = 0; bl < B * L; ++bl) {
        const float* row = logits_data + bl * V;
        float max_val = row[0];
        for (int64_t v = 1; v < V; ++v) {
            if (row[v] > max_val) max_val = row[v];
        }

        float sum_exp = 0.0f;
        for (int64_t v = 0; v < V; ++v) {
            sum_exp += std::exp(row[v] - max_val);
        }
        float log_sum_exp = max_val + std::log(sum_exp);
        float inv_sum_exp = 1.0f / sum_exp;

        float h = 0.0f;
        for (int64_t v = 0; v < V; ++v) {
            float p_v = std::exp(row[v] - max_val) * inv_sum_exp;
            if (p_v > 1e-9f) {
                h -= p_v * (row[v] - log_sum_exp);
            }
        }
        ent_ptr[bl] = h;
    }

    return entropy;
}

} // namespace rlhf
} // namespace openkl
