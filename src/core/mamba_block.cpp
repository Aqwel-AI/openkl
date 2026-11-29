#include "openkl/mamba/mamba_block.hpp"
#include "openkl/mamba/selective_scan.hpp"
#include "openkl/mamba/causal_conv1d.hpp"
#include <cmath>
#include <stdexcept>
#include <cstring>

namespace openkl {
namespace mamba {

MambaBlockState::MambaBlockState(int64_t b_size, int64_t inner_d, int64_t state_d, int64_t conv_d)
    : batch_size(b_size), d_inner(inner_d), d_state(state_d), d_conv(conv_d) {
    conv_state = NDArray::zeros({batch_size, d_inner, d_conv - 1}, DataType::Float32);
    ssm_state = NDArray::zeros({batch_size, d_inner, d_state}, DataType::Float32);
}

void MambaBlockState::reset() {
    if (conv_state) std::memset(conv_state->raw_data(), 0, conv_state->nbytes());
    if (ssm_state) std::memset(ssm_state->raw_data(), 0, ssm_state->nbytes());
}

// Helper: Linear projection Y = X * W^T + bias
// X: [M, K], W: [N, K], bias: [N] (optional) -> Y: [M, N]
static std::shared_ptr<NDArray> matmul_trans_b(const float* X, const float* W, const float* bias,
                                               int64_t M, int64_t K, int64_t N) {
    auto Y = NDArray::create({M, N}, DataType::Float32);
    float* y_ptr = static_cast<float*>(Y->raw_data());

    #pragma omp parallel for collapse(2) schedule(static)
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            float acc = bias ? bias[n] : 0.0f;
            const float* x_row = X + m * K;
            const float* w_row = W + n * K;
            for (int64_t k = 0; k < K; ++k) {
                acc += x_row[k] * w_row[k];
            }
            y_ptr[m * N + n] = acc;
        }
    }
    return Y;
}

std::shared_ptr<NDArray> mamba_forward(const NDArray& hidden_states,
                                       const MambaConfig& config,
                                       const MambaWeights& weights) {
    if (hidden_states.ndim() != 3) {
        throw std::invalid_argument("hidden_states must be 3D [B, L, d_model]");
    }

    int64_t B = hidden_states.shape()[0];
    int64_t L = hidden_states.shape()[1];
    int64_t d_model = hidden_states.shape()[2];
    int64_t d_inner = config.d_inner();
    int64_t d_state = config.d_state;
    int64_t dt_rank = config.dt_rank;

    if (d_model != config.d_model) {
        throw std::invalid_argument("d_model mismatch between tensor and config");
    }

    const float* hs_ptr = static_cast<const float*>(hidden_states.raw_data());
    const float* in_w = static_cast<const float*>(weights.in_proj->raw_data());
    const float* in_b = weights.in_proj_bias ? static_cast<const float*>(weights.in_proj_bias->raw_data()) : nullptr;

    // 1. in_proj: [B * L, d_model] x [2 * d_inner, d_model]^T -> [B * L, 2 * d_inner]
    auto in_proj_out = matmul_trans_b(hs_ptr, in_w, in_b, B * L, d_model, 2 * d_inner);
    const float* in_proj_ptr = static_cast<const float*>(in_proj_out->raw_data());

    // 2. Split and transpose into x [B, d_inner, L] and z [B, d_inner, L]
    auto x_branch = NDArray::create({B, d_inner, L}, DataType::Float32);
    auto z_branch = NDArray::create({B, d_inner, L}, DataType::Float32);
    float* x_ptr = static_cast<float*>(x_branch->raw_data());
    float* z_ptr = static_cast<float*>(z_branch->raw_data());

    #pragma omp parallel for collapse(3) schedule(static)
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t l = 0; l < L; ++l) {
            for (int64_t d = 0; d < d_inner; ++d) {
                int64_t row = b * L + l;
                x_ptr[(b * d_inner + d) * L + l] = in_proj_ptr[row * (2 * d_inner) + d];
                z_ptr[(b * d_inner + d) * L + l] = in_proj_ptr[row * (2 * d_inner) + d_inner + d];
            }
        }
    }

    // 3. 1D Causal Convolution with SiLU activation
    auto x_conv = causal_conv1d(*x_branch, *weights.conv1d_weight,
                                weights.conv1d_bias.get(), "silu");
    const float* x_conv_ptr = static_cast<const float*>(x_conv->raw_data());

    // Transpose x_conv to [B * L, d_inner] for x_proj
    auto x_conv_bl = NDArray::create({B * L, d_inner}, DataType::Float32);
    float* x_conv_bl_ptr = static_cast<float*>(x_conv_bl->raw_data());
    #pragma omp parallel for collapse(3) schedule(static)
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t l = 0; l < L; ++l) {
            for (int64_t d = 0; d < d_inner; ++d) {
                x_conv_bl_ptr[(b * L + l) * d_inner + d] = x_conv_ptr[(b * d_inner + d) * L + l];
            }
        }
    }

    // 4. x_proj: [B * L, d_inner] x [dt_rank + 2 * d_state, d_inner]^T -> [B * L, dt_rank + 2 * d_state]
    int64_t x_proj_out_dim = dt_rank + 2 * d_state;
    const float* x_proj_w = static_cast<const float*>(weights.x_proj->raw_data());
    auto x_proj_res = matmul_trans_b(x_conv_bl_ptr, x_proj_w, nullptr, B * L, d_inner, x_proj_out_dim);
    const float* x_proj_ptr = static_cast<const float*>(x_proj_res->raw_data());

    // Split into dt [B * L, dt_rank], B_mat [B, d_state, L], C_mat [B, d_state, L]
    auto dt_bl = NDArray::create({B * L, dt_rank}, DataType::Float32);
    auto B_mat = NDArray::create({B, d_state, L}, DataType::Float32);
    auto C_mat = NDArray::create({B, d_state, L}, DataType::Float32);
    float* dt_bl_ptr = static_cast<float*>(dt_bl->raw_data());
    float* b_mat_ptr = static_cast<float*>(B_mat->raw_data());
    float* c_mat_ptr = static_cast<float*>(C_mat->raw_data());

    #pragma omp parallel for collapse(2) schedule(static)
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t l = 0; l < L; ++l) {
            int64_t row = b * L + l;
            const float* row_ptr = x_proj_ptr + row * x_proj_out_dim;

            for (int64_t r = 0; r < dt_rank; ++r) {
                dt_bl_ptr[row * dt_rank + r] = row_ptr[r];
            }
            for (int64_t n = 0; n < d_state; ++n) {
                b_mat_ptr[(b * d_state + n) * L + l] = row_ptr[dt_rank + n];
                c_mat_ptr[(b * d_state + n) * L + l] = row_ptr[dt_rank + d_state + n];
            }
        }
    }

    // 5. dt_proj: [B * L, dt_rank] x [d_inner, dt_rank]^T -> [B * L, d_inner]
    const float* dt_proj_w = static_cast<const float*>(weights.dt_proj->raw_data());
    const float* dt_proj_b = static_cast<const float*>(weights.dt_proj_bias->raw_data());
    auto dt_inner_bl = matmul_trans_b(dt_bl_ptr, dt_proj_w, dt_proj_b, B * L, dt_rank, d_inner);
    const float* dt_inner_ptr = static_cast<const float*>(dt_inner_bl->raw_data());

    // Transpose dt to [B, d_inner, L]
    auto delta = NDArray::create({B, d_inner, L}, DataType::Float32);
    float* delta_ptr = static_cast<float*>(delta->raw_data());
    #pragma omp parallel for collapse(3) schedule(static)
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t l = 0; l < L; ++l) {
            for (int64_t d = 0; d < d_inner; ++d) {
                delta_ptr[(b * d_inner + d) * L + l] = dt_inner_ptr[(b * L + l) * d_inner + d];
            }
        }
    }

    // 6. Compute continuous diagonal A = -exp(A_log)
    auto A = NDArray::create({d_inner, d_state}, DataType::Float32);
    const float* a_log_ptr = static_cast<const float*>(weights.A_log->raw_data());
    float* a_ptr = static_cast<float*>(A->raw_data());
    for (int64_t i = 0; i < d_inner * d_state; ++i) {
        a_ptr[i] = -std::exp(a_log_ptr[i]);
    }

    // 7. Fused Selective Scan with z_branch gating
    auto y = selective_scan(*x_conv, *delta, *A, *B_mat, *C_mat,
                            weights.D.get(), z_branch.get(), /*delta_softplus=*/true);
    const float* y_ptr = static_cast<const float*>(y->raw_data());

    // Transpose y [B, d_inner, L] to [B * L, d_inner]
    auto y_bl = NDArray::create({B * L, d_inner}, DataType::Float32);
    float* y_bl_ptr = static_cast<float*>(y_bl->raw_data());
    #pragma omp parallel for collapse(3) schedule(static)
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t l = 0; l < L; ++l) {
            for (int64_t d = 0; d < d_inner; ++d) {
                y_bl_ptr[(b * L + l) * d_inner + d] = y_ptr[(b * d_inner + d) * L + l];
            }
        }
    }

    // 8. out_proj: [B * L, d_inner] x [d_model, d_inner]^T -> [B * L, d_model]
    const float* out_w = static_cast<const float*>(weights.out_proj->raw_data());
    const float* out_b = weights.out_proj_bias ? static_cast<const float*>(weights.out_proj_bias->raw_data()) : nullptr;
    auto final_out = matmul_trans_b(y_bl_ptr, out_w, out_b, B * L, d_inner, d_model);

    // Reshape to [B, L, d_model]
    return final_out->reshape({B, L, d_model});
}

std::shared_ptr<NDArray> mamba_step(const NDArray& token_state,
                                    MambaBlockState& block_state,
                                    const MambaConfig& config,
                                    const MambaWeights& weights) {
    if (token_state.ndim() != 2) {
        throw std::invalid_argument("token_state must be 2D [B, d_model] in mamba_step");
    }

    int64_t B = token_state.shape()[0];
    int64_t d_model = token_state.shape()[1];
    int64_t d_inner = config.d_inner();
    int64_t d_state = config.d_state;
    int64_t dt_rank = config.dt_rank;

    const float* tok_ptr = static_cast<const float*>(token_state.raw_data());
    const float* in_w = static_cast<const float*>(weights.in_proj->raw_data());
    const float* in_b = weights.in_proj_bias ? static_cast<const float*>(weights.in_proj_bias->raw_data()) : nullptr;

    // 1. in_proj: [B, d_model] x [2 * d_inner, d_model]^T -> [B, 2 * d_inner]
    auto in_proj_out = matmul_trans_b(tok_ptr, in_w, in_b, B, d_model, 2 * d_inner);
    const float* in_proj_ptr = static_cast<const float*>(in_proj_out->raw_data());

    auto x_t = NDArray::create({B, d_inner}, DataType::Float32);
    auto z_t = NDArray::create({B, d_inner}, DataType::Float32);
    float* x_ptr = static_cast<float*>(x_t->raw_data());
    float* z_ptr = static_cast<float*>(z_t->raw_data());

    #pragma omp parallel for collapse(2) schedule(static)
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t d = 0; d < d_inner; ++d) {
            x_ptr[b * d_inner + d] = in_proj_ptr[b * (2 * d_inner) + d];
            z_ptr[b * d_inner + d] = in_proj_ptr[b * (2 * d_inner) + d_inner + d];
        }
    }

    // 2. 1D Causal Convolution state update
    auto x_conv = causal_conv1d_update(*x_t, *block_state.conv_state,
                                       *weights.conv1d_weight, weights.conv1d_bias.get(), "silu");
    const float* x_conv_ptr = static_cast<const float*>(x_conv->raw_data());

    // 3. x_proj: [B, d_inner] x [dt_rank + 2 * d_state, d_inner]^T -> [B, dt_rank + 2 * d_state]
    int64_t x_proj_out_dim = dt_rank + 2 * d_state;
    const float* x_proj_w = static_cast<const float*>(weights.x_proj->raw_data());
    auto x_proj_res = matmul_trans_b(x_conv_ptr, x_proj_w, nullptr, B, d_inner, x_proj_out_dim);
    const float* x_proj_ptr = static_cast<const float*>(x_proj_res->raw_data());

    auto dt_b = NDArray::create({B, dt_rank}, DataType::Float32);
    auto B_mat = NDArray::create({B, d_state}, DataType::Float32);
    auto C_mat = NDArray::create({B, d_state}, DataType::Float32);
    float* dt_b_ptr = static_cast<float*>(dt_b->raw_data());
    float* b_mat_ptr = static_cast<float*>(B_mat->raw_data());
    float* c_mat_ptr = static_cast<float*>(C_mat->raw_data());

    #pragma omp parallel for schedule(static)
    for (int64_t b = 0; b < B; ++b) {
        const float* row_ptr = x_proj_ptr + b * x_proj_out_dim;
        for (int64_t r = 0; r < dt_rank; ++r) {
            dt_b_ptr[b * dt_rank + r] = row_ptr[r];
        }
        for (int64_t n = 0; n < d_state; ++n) {
            b_mat_ptr[b * d_state + n] = row_ptr[dt_rank + n];
            c_mat_ptr[b * d_state + n] = row_ptr[dt_rank + d_state + n];
        }
    }

    // 4. dt_proj: [B, dt_rank] x [d_inner, dt_rank]^T -> [B, d_inner]
    const float* dt_proj_w = static_cast<const float*>(weights.dt_proj->raw_data());
    const float* dt_proj_b = static_cast<const float*>(weights.dt_proj_bias->raw_data());
    auto delta_t = matmul_trans_b(dt_b_ptr, dt_proj_w, dt_proj_b, B, dt_rank, d_inner);

    // 5. Diagonal A = -exp(A_log)
    auto A = NDArray::create({d_inner, d_state}, DataType::Float32);
    const float* a_log_ptr = static_cast<const float*>(weights.A_log->raw_data());
    float* a_ptr = static_cast<float*>(A->raw_data());
    for (int64_t i = 0; i < d_inner * d_state; ++i) {
        a_ptr[i] = -std::exp(a_log_ptr[i]);
    }

    // 6. Selective state update
    auto y = selective_state_update(*block_state.ssm_state, *x_conv, *delta_t,
                                    *A, *B_mat, *C_mat, weights.D.get(), z_t.get(), true);
    const float* y_ptr = static_cast<const float*>(y->raw_data());

    // 7. out_proj: [B, d_inner] x [d_model, d_inner]^T -> [B, d_model]
    const float* out_w = static_cast<const float*>(weights.out_proj->raw_data());
    const float* out_b = weights.out_proj_bias ? static_cast<const float*>(weights.out_proj_bias->raw_data()) : nullptr;
    return matmul_trans_b(y_ptr, out_w, out_b, B, d_inner, d_model);
}

} // namespace mamba
} // namespace openkl
