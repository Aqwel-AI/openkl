#include "openkl/mamba/discretization.hpp"
#include <cmath>
#include <stdexcept>

namespace openkl {
namespace mamba {

std::shared_ptr<NDArray> discretize_A(const NDArray& delta,
                                      const NDArray& A,
                                      DiscretizeMethod method) {
    if (A.ndim() != 2) {
        throw std::invalid_argument("A must have 2 dimensions [D, N] in discretize_A");
    }
    int64_t D = A.shape()[0];
    int64_t N = A.shape()[1];

    if (delta.ndim() == 3) {
        // delta is [B, D, L]
        int64_t B = delta.shape()[0];
        if (delta.shape()[1] != D) {
            throw std::invalid_argument("Channel dimension D of delta must match A [D, N]");
        }
        int64_t L = delta.shape()[2];

        std::vector<int64_t> out_shape = {B, D, L, N};
        auto out = NDArray::create(out_shape, DataType::Float32);

        const float* d_ptr = static_cast<const float*>(delta.raw_data());
        const float* a_ptr = static_cast<const float*>(A.raw_data());
        float* out_ptr = static_cast<float*>(out->raw_data());

        #pragma omp parallel for collapse(3) schedule(static)
        for (int64_t b = 0; b < B; ++b) {
            for (int64_t d = 0; d < D; ++d) {
                for (int64_t t = 0; t < L; ++t) {
                    float dt = d_ptr[(b * D + d) * L + t];
                    int64_t base_idx = ((b * D + d) * L + t) * N;
                    for (int64_t n = 0; n < N; ++n) {
                        float an = a_ptr[d * N + n];
                        float prod = dt * an;
                        float val = 0.0f;
                        if (method == DiscretizeMethod::ZOH) {
                            val = std::exp(prod);
                        } else if (method == DiscretizeMethod::Bilinear) {
                            val = (1.0f + 0.5f * prod) / (1.0f - 0.5f * prod);
                        } else if (method == DiscretizeMethod::Euler) {
                            val = 1.0f + prod;
                        }
                        out_ptr[base_idx + n] = val;
                    }
                }
            }
        }
        return out;
    } else if (delta.ndim() == 1) {
        // delta is [D]
        if (delta.shape()[0] != D) {
            throw std::invalid_argument("delta [D] must match A [D, N]");
        }
        auto out = NDArray::create({D, N}, DataType::Float32);
        const float* d_ptr = static_cast<const float*>(delta.raw_data());
        const float* a_ptr = static_cast<const float*>(A.raw_data());
        float* out_ptr = static_cast<float*>(out->raw_data());

        #pragma omp parallel for collapse(2) schedule(static)
        for (int64_t d = 0; d < D; ++d) {
            for (int64_t n = 0; n < N; ++n) {
                float dt = d_ptr[d];
                float an = a_ptr[d * N + n];
                float prod = dt * an;
                float val = 0.0f;
                if (method == DiscretizeMethod::ZOH) {
                    val = std::exp(prod);
                } else if (method == DiscretizeMethod::Bilinear) {
                    val = (1.0f + 0.5f * prod) / (1.0f - 0.5f * prod);
                } else if (method == DiscretizeMethod::Euler) {
                    val = 1.0f + prod;
                }
                out_ptr[d * N + n] = val;
            }
        }
        return out;
    }

    throw std::invalid_argument("Unsupported delta shape in discretize_A (expected [B, D, L] or [D])");
}

std::shared_ptr<NDArray> discretize_B(const NDArray& delta,
                                      const NDArray& A,
                                      const NDArray& B) {
    if (delta.ndim() != 3) {
        throw std::invalid_argument("delta must be 3D [B, D, L] in discretize_B");
    }
    if (A.ndim() != 2) {
        throw std::invalid_argument("A must be 2D [D, N] in discretize_B");
    }
    if (B.ndim() != 3) {
        throw std::invalid_argument("B must be 3D [B, N, L] in discretize_B");
    }

    int64_t batch = delta.shape()[0];
    int64_t D = delta.shape()[1];
    int64_t L = delta.shape()[2];
    int64_t N = A.shape()[1];

    if (A.shape()[0] != D) {
        throw std::invalid_argument("A [D, N] must match delta D dimension");
    }
    if (B.shape()[0] != batch || B.shape()[1] != N || B.shape()[2] != L) {
        throw std::invalid_argument("B must match [B, N, L]");
    }

    auto out = NDArray::create({batch, D, L, N}, DataType::Float32);

    const float* d_ptr = static_cast<const float*>(delta.raw_data());
    const float* a_ptr = static_cast<const float*>(A.raw_data());
    const float* b_ptr = static_cast<const float*>(B.raw_data());
    float* out_ptr = static_cast<float*>(out->raw_data());

    #pragma omp parallel for collapse(3) schedule(static)
    for (int64_t b = 0; b < batch; ++b) {
        for (int64_t d = 0; d < D; ++d) {
            for (int64_t t = 0; t < L; ++t) {
                float dt = d_ptr[(b * D + d) * L + t];
                int64_t base_idx = ((b * D + d) * L + t) * N;
                for (int64_t n = 0; n < N; ++n) {
                    float an = a_ptr[d * N + n];
                    float bn = b_ptr[(b * N + n) * L + t];
                    float prod = dt * an;

                    float coeff = 0.0f;
                    if (std::abs(prod) < 1e-4f) {
                        coeff = dt * (1.0f + 0.5f * prod);
                    } else {
                        coeff = (std::exp(prod) - 1.0f) / an;
                    }
                    out_ptr[base_idx + n] = coeff * bn;
                }
            }
        }
    }

    return out;
}

} // namespace mamba
} // namespace openkl
