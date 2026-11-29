#include "openkl/autograd/relational_nodes.hpp"
#include <cmath>
#include <cstring>
#include <algorithm>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace openkl {
namespace autograd {

void groupby_sum_backward(
    const uint64_t* group_ids,
    const float* grad_out,
    float* grad_in,
    size_t num_rows
) {
    if (!group_ids || !grad_out || !grad_in || num_rows == 0) return;

    for (size_t i = 0; i < num_rows; ++i) {
        grad_in[i] = grad_out[group_ids[i]];
    }
}

void groupby_mean_backward(
    const uint64_t* group_ids,
    const float* grad_out,
    const int64_t* group_counts,
    float* grad_in,
    size_t num_rows
) {
    if (!group_ids || !grad_out || !group_counts || !grad_in || num_rows == 0) return;

    for (size_t i = 0; i < num_rows; ++i) {
        uint64_t gid = group_ids[i];
        int64_t cnt = group_counts[gid];
        float denom = (cnt > 0) ? static_cast<float>(cnt) : 1.0f;
        grad_in[i] = grad_out[gid] / denom;
    }
}

void join_inner_backward(
    const uint64_t* left_indices,
    const uint64_t* right_indices,
    const float* grad_out,
    size_t join_rows,
    float* grad_left,
    size_t left_rows,
    float* grad_right,
    size_t right_rows
) {
    if (!grad_out) return;

    if (grad_left && left_rows > 0) {
        std::memset(grad_left, 0, left_rows * sizeof(float));
    }
    if (grad_right && right_rows > 0) {
        std::memset(grad_right, 0, right_rows * sizeof(float));
    }

    for (size_t m = 0; m < join_rows; ++m) {
        float g = grad_out[m];
        if (grad_left && left_indices) {
            uint64_t l_idx = left_indices[m];
            if (l_idx < left_rows) {
                grad_left[l_idx] += g;
            }
        }
        if (grad_right && right_indices) {
            uint64_t r_idx = right_indices[m];
            if (r_idx < right_rows) {
                grad_right[r_idx] += g;
            }
        }
    }
}

void filter_backward(
    const uint64_t* selected_indices,
    const float* grad_out,
    float* grad_in,
    size_t num_selected,
    size_t total_rows
) {
    if (!grad_in || total_rows == 0) return;
    std::memset(grad_in, 0, total_rows * sizeof(float));

    if (!selected_indices || !grad_out || num_selected == 0) return;

    for (size_t m = 0; m < num_selected; ++m) {
        uint64_t idx = selected_indices[m];
        if (idx < total_rows) {
            grad_in[idx] += grad_out[m];
        }
    }
}

static inline float fast_sigmoid(float z) {
    if (z >= 16.0f) return 1.0f;
    if (z <= -16.0f) return 0.0f;
    return 1.0f / (1.0f + std::exp(-z));
}

void soft_filter_forward(
    const float* x,
    const float* cond,
    float* y,
    float* weights_out,
    size_t n,
    float beta,
    float threshold
) {
    if (!x || !cond || !y || n == 0) return;

    for (size_t i = 0; i < n; ++i) {
        float z = beta * (cond[i] - threshold);
        float w = fast_sigmoid(z);
        if (weights_out) weights_out[i] = w;
        y[i] = x[i] * w;
    }
}

void soft_filter_backward(
    const float* grad_out,
    const float* x,
    const float* weights,
    float* grad_x,
    float* grad_cond,
    size_t n,
    float beta
) {
    if (!grad_out || !x || !weights || n == 0) return;

    for (size_t i = 0; i < n; ++i) {
        float g = grad_out[i];
        float w = weights[i];
        if (grad_x) {
            grad_x[i] = g * w;
        }
        if (grad_cond) {
            // d(w)/d(cond) = beta * w * (1 - w)
            // d(y)/d(cond) = x * beta * w * (1 - w)
            grad_cond[i] = g * x[i] * beta * w * (1.0f - w);
        }
    }
}

} // namespace autograd
} // namespace openkl
