#include "openkl/transformer/transformer_ops.hpp"
#include <cmath>
#include <stdexcept>
#include <algorithm>
#include <random>
#include <limits>
#include <numeric>

namespace openkl {
namespace transformer {

namespace {

inline float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float gelu(float x) {
    const float kSqrt2OverPi = 0.7978845608f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

} // namespace

std::shared_ptr<NDArray> fused_swiglu(
    const NDArray& x,
    const NDArray& w_gate,
    const NDArray& w_up,
    const NDArray& w_down,
    const NDArray* b_down
) {
    if (w_gate.ndim() != 2 || w_up.ndim() != 2 || w_down.ndim() != 2) {
        throw std::invalid_argument("fused_swiglu: weights must be 2D matrices");
    }

    int64_t hidden_dim = w_gate.shape()[0];
    int64_t in_features = w_gate.shape()[1];
    int64_t out_features = w_down.shape()[0];

    if (w_up.shape()[0] != hidden_dim || w_up.shape()[1] != in_features) {
        throw std::invalid_argument("fused_swiglu: w_up shape must match w_gate shape");
    }
    if (w_down.shape()[1] != hidden_dim) {
        throw std::invalid_argument("fused_swiglu: w_down shape[1] must match hidden_dim");
    }

    auto x_c = x.astype(DataType::Float32, false)->ascontiguousarray();
    auto wg_c = w_gate.astype(DataType::Float32, false)->ascontiguousarray();
    auto wu_c = w_up.astype(DataType::Float32, false)->ascontiguousarray();
    auto wd_c = w_down.astype(DataType::Float32, false)->ascontiguousarray();

    int64_t total_tokens = x.size() / in_features;
    auto out_shape = x.shape();
    out_shape.back() = out_features;
    auto out = NDArray::zeros(out_shape, DataType::Float32);

    const float* x_ptr = static_cast<const float*>(x_c->raw_data());
    const float* wg_ptr = static_cast<const float*>(wg_c->raw_data());
    const float* wu_ptr = static_cast<const float*>(wu_c->raw_data());
    const float* wd_ptr = static_cast<const float*>(wd_c->raw_data());
    const float* bd_ptr = b_down ? static_cast<const float*>(b_down->raw_data()) : nullptr;
    float* out_ptr = static_cast<float*>(out->raw_data());

    std::vector<float> act(hidden_dim);

    for (int64_t m = 0; m < total_tokens; ++m) {
        const float* x_tok = x_ptr + m * in_features;
        float* o_tok = out_ptr + m * out_features;

        // 1. Fused Gate and Up projections with SiLU activation
        for (int64_t h = 0; h < hidden_dim; ++h) {
            const float* wg_row = wg_ptr + h * in_features;
            const float* wu_row = wu_ptr + h * in_features;

            float gate = 0.0f;
            float up = 0.0f;
            for (int64_t k = 0; k < in_features; ++k) {
                gate += x_tok[k] * wg_row[k];
                up += x_tok[k] * wu_row[k];
            }
            act[h] = gate * silu(up);
        }

        // 2. Down projection: act @ W_down.T + b_down
        for (int64_t o = 0; o < out_features; ++o) {
            const float* wd_row = wd_ptr + o * hidden_dim;
            float sum = bd_ptr ? bd_ptr[o] : 0.0f;
            for (int64_t h = 0; h < hidden_dim; ++h) {
                sum += act[h] * wd_row[h];
            }
            o_tok[o] = sum;
        }
    }

    return out;
}

std::shared_ptr<NDArray> fused_geglu(
    const NDArray& x,
    const NDArray& w_gate,
    const NDArray& w_up,
    const NDArray& w_down,
    const NDArray* b_down
) {
    if (w_gate.ndim() != 2 || w_up.ndim() != 2 || w_down.ndim() != 2) {
        throw std::invalid_argument("fused_geglu: weights must be 2D matrices");
    }

    int64_t hidden_dim = w_gate.shape()[0];
    int64_t in_features = w_gate.shape()[1];
    int64_t out_features = w_down.shape()[0];

    auto x_c = x.astype(DataType::Float32, false)->ascontiguousarray();
    auto wg_c = w_gate.astype(DataType::Float32, false)->ascontiguousarray();
    auto wu_c = w_up.astype(DataType::Float32, false)->ascontiguousarray();
    auto wd_c = w_down.astype(DataType::Float32, false)->ascontiguousarray();

    int64_t total_tokens = x.size() / in_features;
    auto out_shape = x.shape();
    out_shape.back() = out_features;
    auto out = NDArray::zeros(out_shape, DataType::Float32);

    const float* x_ptr = static_cast<const float*>(x_c->raw_data());
    const float* wg_ptr = static_cast<const float*>(wg_c->raw_data());
    const float* wu_ptr = static_cast<const float*>(wu_c->raw_data());
    const float* wd_ptr = static_cast<const float*>(wd_c->raw_data());
    const float* bd_ptr = b_down ? static_cast<const float*>(b_down->raw_data()) : nullptr;
    float* out_ptr = static_cast<float*>(out->raw_data());

    std::vector<float> act(hidden_dim);

    for (int64_t m = 0; m < total_tokens; ++m) {
        const float* x_tok = x_ptr + m * in_features;
        float* o_tok = out_ptr + m * out_features;

        // Fused Gate and Up projections with GELU activation
        for (int64_t h = 0; h < hidden_dim; ++h) {
            const float* wg_row = wg_ptr + h * in_features;
            const float* wu_row = wu_ptr + h * in_features;

            float gate = 0.0f;
            float up = 0.0f;
            for (int64_t k = 0; k < in_features; ++k) {
                gate += x_tok[k] * wg_row[k];
                up += x_tok[k] * wu_row[k];
            }
            act[h] = gate * gelu(up);
        }

        // Down projection
        for (int64_t o = 0; o < out_features; ++o) {
            const float* wd_row = wd_ptr + o * hidden_dim;
            float sum = bd_ptr ? bd_ptr[o] : 0.0f;
            for (int64_t h = 0; h < hidden_dim; ++h) {
                sum += act[h] * wd_row[h];
            }
            o_tok[o] = sum;
        }
    }

    return out;
}

SpeculativeResult speculative_verify(
    const NDArray& target_logits,
    const std::vector<int64_t>& draft_tokens,
    const std::vector<double>& draft_probs,
    double temperature,
    uint64_t random_seed
) {
    int64_t K = static_cast<int64_t>(draft_tokens.size());
    if (target_logits.ndim() != 2) {
        throw std::invalid_argument("speculative_verify: target_logits must be 2D [K+1, vocab_size]");
    }
    if (target_logits.shape()[0] < K + 1) {
        throw std::invalid_argument("speculative_verify: target_logits rows must be >= K + 1");
    }
    if (static_cast<int64_t>(draft_probs.size()) != K) {
        throw std::invalid_argument("speculative_verify: draft_probs size must match draft_tokens");
    }

    int64_t vocab_size = target_logits.shape()[1];
    auto tl_c = target_logits.astype(DataType::Float32, false)->ascontiguousarray();
    const float* logits_ptr = static_cast<const float*>(tl_c->raw_data());

    std::mt19937_64 rng(random_seed > 0 ? random_seed : 42);
    std::uniform_real_distribution<double> uniform_dist(0.0, 1.0);

    float temp = static_cast<float>(temperature > 0.0 ? temperature : 1.0);
    float inv_temp = 1.0f / temp;

    SpeculativeResult result;
    result.bonus_token = -1;

    // Helper: sample token index from logits vector
    auto sample_from_logits = [&](const float* row_logits) -> int64_t {
        std::vector<double> probs(vocab_size);
        float max_l = -std::numeric_limits<float>::infinity();
        for (int64_t v = 0; v < vocab_size; ++v) {
            max_l = std::max(max_l, row_logits[v] * inv_temp);
        }
        double sum_exp = 0.0;
        for (int64_t v = 0; v < vocab_size; ++v) {
            double p = std::exp(static_cast<double>(row_logits[v] * inv_temp - max_l));
            probs[v] = p;
            sum_exp += p;
        }
        double inv_sum = 1.0 / sum_exp;
        double r = uniform_dist(rng);
        double cum = 0.0;
        for (int64_t v = 0; v < vocab_size; ++v) {
            cum += probs[v] * inv_sum;
            if (r <= cum || v == vocab_size - 1) {
                return v;
            }
        }
        return vocab_size - 1;
    };

    int64_t rejection_index = -1;

    for (int64_t k = 0; k < K; ++k) {
        const float* row = logits_ptr + k * vocab_size;
        int64_t tok = draft_tokens[k];

        // Softmax for position k
        float max_l = -std::numeric_limits<float>::infinity();
        for (int64_t v = 0; v < vocab_size; ++v) {
            max_l = std::max(max_l, row[v] * inv_temp);
        }
        double sum_exp = 0.0;
        for (int64_t v = 0; v < vocab_size; ++v) {
            sum_exp += std::exp(static_cast<double>(row[v] * inv_temp - max_l));
        }
        double p_target = std::exp(static_cast<double>(row[tok] * inv_temp - max_l)) / sum_exp;
        double q_draft = std::max(draft_probs[k], 1e-12);

        double alpha = std::min(1.0, p_target / q_draft);
        double u = uniform_dist(rng);

        if (u < alpha) {
            // Accepted!
            result.accepted_tokens.push_back(tok);
        } else {
            // Rejected!
            rejection_index = k;
            break;
        }
    }

    result.num_accepted = static_cast<int64_t>(result.accepted_tokens.size());
    result.acceptance_rate = K > 0 ? (static_cast<double>(result.num_accepted) / static_cast<double>(K)) : 0.0;

    if (rejection_index >= 0) {
        // Sample bonus token from the rejected position's target logits
        result.bonus_token = sample_from_logits(logits_ptr + rejection_index * vocab_size);
    } else {
        // All K tokens accepted! Sample bonus token from position K
        result.bonus_token = sample_from_logits(logits_ptr + K * vocab_size);
    }

    return result;
}

} // namespace transformer
} // namespace openkl
