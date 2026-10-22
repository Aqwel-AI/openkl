#pragma once

#include "openkl/core/column.hpp"
#include <vector>
#include <memory>
#include <cstdint>

namespace openkl {
namespace autograd {

/**
 * Phase 304: Differentiable Relational Algebra & Autograd Kernels.
 * Computes exact vector-Jacobian products (subgradients) for database operations:
 * GroupBy aggregations, Relational Joins, and Hard/Soft Filters.
 */

// GroupBy-Sum backward: scatter group gradients back to original rows
// grad_in[i] = grad_out[group_id[i]]
void groupby_sum_backward(
    const uint64_t* group_ids,
    const float* grad_out,
    float* grad_in,
    size_t num_rows
);

// GroupBy-Mean backward: scatter normalized group gradients
// grad_in[i] = grad_out[group_id[i]] / group_counts[group_id[i]]
void groupby_mean_backward(
    const uint64_t* group_ids,
    const float* grad_out,
    const int64_t* group_counts,
    float* grad_in,
    size_t num_rows
);

// Relational Join backward: scatter-add join gradients back to left and right inputs
void join_inner_backward(
    const uint64_t* left_indices,
    const uint64_t* right_indices,
    const float* grad_out,
    size_t join_rows,
    float* grad_left,
    size_t left_rows,
    float* grad_right,
    size_t right_rows
);

// Filter backward: scatter filtered gradients back to original positions
void filter_backward(
    const uint64_t* selected_indices,
    const float* grad_out,
    float* grad_in,
    size_t num_selected,
    size_t total_rows
);

// Soft-Filter forward & backward with sigmoid relaxation
// Forward: y[i] = x[i] * sigmoid(beta * (cond[i] - threshold))
// Backward: grad_x[i] = grad_out[i] * w[i]
//           grad_cond[i] = grad_out[i] * x[i] * beta * w[i] * (1 - w[i])
void soft_filter_forward(
    const float* x,
    const float* cond,
    float* y,
    float* weights_out,
    size_t n,
    float beta,
    float threshold
);

void soft_filter_backward(
    const float* grad_out,
    const float* x,
    const float* weights,
    float* grad_x,
    float* grad_cond,
    size_t n,
    float beta
);

} // namespace autograd
} // namespace openkl
