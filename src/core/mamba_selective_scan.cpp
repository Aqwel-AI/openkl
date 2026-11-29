#include "openkl/mamba/selective_scan.hpp"
#include <cmath>
#include <vector>
#include <stdexcept>
#include <cstring>

namespace openkl {
namespace mamba {

static inline float softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

static inline float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

std::shared_ptr<NDArray> selective_scan(const NDArray& u,
                                        const NDArray& delta,
                                        const NDArray& A,
                                        const NDArray& B,
                                        const NDArray& C,
                                        const NDArray* D,
                                        const NDArray* z,
                                        bool delta_softplus) {
    if (u.ndim() != 3 || delta.ndim() != 3) {
        throw std::invalid_argument("u and delta must be 3D [B, D, L] in selective_scan");
    }

    int64_t batch = u.shape()[0];
    int64_t dim = u.shape()[1];
    int64_t seq_len = u.shape()[2];

    if (delta.shape()[0] != batch || delta.shape()[1] != dim || delta.shape()[2] != seq_len) {
        throw std::invalid_argument("delta shape must match u [B, D, L]");
    }

    if (A.ndim() != 2 || A.shape()[0] != dim) {
        throw std::invalid_argument("A must be [D, N] with D matching u");
    }
    int64_t N = A.shape()[1];

    if (B.ndim() != 3 || B.shape()[0] != batch || B.shape()[1] != N || B.shape()[2] != seq_len) {
        throw std::invalid_argument("B must be [B, N, L]");
    }
    if (C.ndim() != 3 || C.shape()[0] != batch || C.shape()[1] != N || C.shape()[2] != seq_len) {
        throw std::invalid_argument("C must be [B, N, L]");
    }

    const float* d_vec = nullptr;
    if (D) {
        if (D->ndim() != 1 || D->shape()[0] != dim) {
            throw std::invalid_argument("D must be 1D [D]");
        }
        d_vec = static_cast<const float*>(D->raw_data());
    }

    const float* z_ptr = nullptr;
    if (z) {
        if (z->shape() != u.shape()) {
            throw std::invalid_argument("z must match u shape [B, D, L]");
        }
        z_ptr = static_cast<const float*>(z->raw_data());
    }

    auto output = NDArray::create({batch, dim, seq_len}, DataType::Float32);

    const float* u_ptr = static_cast<const float*>(u.raw_data());
    const float* dt_ptr = static_cast<const float*>(delta.raw_data());
    const float* a_ptr = static_cast<const float*>(A.raw_data());
    const float* b_ptr = static_cast<const float*>(B.raw_data());
    const float* c_ptr = static_cast<const float*>(C.raw_data());
    float* out_ptr = static_cast<float*>(output->raw_data());

    #pragma omp parallel for collapse(2) schedule(static)
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t d = 0; d < dim; ++d) {
            std::vector<float> h(N, 0.0f);
            const float* a_d = a_ptr + d * N;
            float D_val = d_vec ? d_vec[d] : 0.0f;

            for (int64_t t = 0; t < seq_len; ++t) {
                int64_t u_idx = (b * dim + d) * seq_len + t;
                float u_val = u_ptr[u_idx];
                float dt = dt_ptr[u_idx];
                if (delta_softplus) {
                    dt = softplus(dt);
                }

                float y = 0.0f;
                for (int64_t n = 0; n < N; ++n) {
                    float b_val = b_ptr[(b * N + n) * seq_len + t];
                    float c_val = c_ptr[(b * N + n) * seq_len + t];

                    float a_bar = std::exp(dt * a_d[n]);
                    float b_bar = dt * b_val;

                    h[n] = a_bar * h[n] + b_bar * u_val;
                    y += h[n] * c_val;
                }

                if (d_vec) {
                    y += D_val * u_val;
                }

                if (z_ptr) {
                    float z_val = z_ptr[u_idx];
                    y *= silu(z_val);
                }

                out_ptr[u_idx] = y;
            }
        }
    }

    return output;
}

std::shared_ptr<NDArray> selective_state_update(NDArray& state,
                                                const NDArray& u_t,
                                                const NDArray& delta_t,
                                                const NDArray& A,
                                                const NDArray& B_t,
                                                const NDArray& C_t,
                                                const NDArray* D,
                                                const NDArray* z_t,
                                                bool delta_softplus) {
    if (state.ndim() != 3) {
        throw std::invalid_argument("state must be 3D [B, D, N] in selective_state_update");
    }

    int64_t batch = state.shape()[0];
    int64_t dim = state.shape()[1];
    int64_t N = state.shape()[2];

    if (u_t.ndim() != 2 || u_t.shape()[0] != batch || u_t.shape()[1] != dim) {
        throw std::invalid_argument("u_t must be [B, D]");
    }
    if (delta_t.ndim() != 2 || delta_t.shape()[0] != batch || delta_t.shape()[1] != dim) {
        throw std::invalid_argument("delta_t must be [B, D]");
    }
    if (A.ndim() != 2 || A.shape()[0] != dim || A.shape()[1] != N) {
        throw std::invalid_argument("A must be [D, N]");
    }
    if (B_t.ndim() != 2 || B_t.shape()[0] != batch || B_t.shape()[1] != N) {
        throw std::invalid_argument("B_t must be [B, N]");
    }
    if (C_t.ndim() != 2 || C_t.shape()[0] != batch || C_t.shape()[1] != N) {
        throw std::invalid_argument("C_t must be [B, N]");
    }

    const float* d_vec = nullptr;
    if (D) {
        if (D->ndim() != 1 || D->shape()[0] != dim) {
            throw std::invalid_argument("D must be 1D [D]");
        }
        d_vec = static_cast<const float*>(D->raw_data());
    }

    const float* z_ptr = nullptr;
    if (z_t) {
        if (z_t->ndim() != 2 || z_t->shape()[0] != batch || z_t->shape()[1] != dim) {
            throw std::invalid_argument("z_t must be [B, D]");
        }
        z_ptr = static_cast<const float*>(z_t->raw_data());
    }

    auto output = NDArray::create({batch, dim}, DataType::Float32);

    float* h_state = static_cast<float*>(state.raw_data());
    const float* u_ptr = static_cast<const float*>(u_t.raw_data());
    const float* dt_ptr = static_cast<const float*>(delta_t.raw_data());
    const float* a_ptr = static_cast<const float*>(A.raw_data());
    const float* b_ptr = static_cast<const float*>(B_t.raw_data());
    const float* c_ptr = static_cast<const float*>(C_t.raw_data());
    float* out_ptr = static_cast<float*>(output->raw_data());

    #pragma omp parallel for collapse(2) schedule(static)
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t d = 0; d < dim; ++d) {
            float* h = h_state + (b * dim + d) * N;
            const float* a_d = a_ptr + d * N;
            int64_t bd_idx = b * dim + d;

            float u_val = u_ptr[bd_idx];
            float dt = dt_ptr[bd_idx];
            if (delta_softplus) {
                dt = softplus(dt);
            }

            float y = 0.0f;
            for (int64_t n = 0; n < N; ++n) {
                float b_val = b_ptr[b * N + n];
                float c_val = c_ptr[b * N + n];

                float a_bar = std::exp(dt * a_d[n]);
                float b_bar = dt * b_val;

                h[n] = a_bar * h[n] + b_bar * u_val;
                y += h[n] * c_val;
            }

            if (d_vec) {
                y += d_vec[d] * u_val;
            }

            if (z_ptr) {
                float z_val = z_ptr[bd_idx];
                y *= silu(z_val);
            }

            out_ptr[bd_idx] = y;
        }
    }

    return output;
}

} // namespace mamba
} // namespace openkl
