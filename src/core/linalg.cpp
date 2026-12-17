#ifdef OPENKL_ENABLE_METAL
#include "../metal/metal_engine.h"
#endif
#include "openkl/device/dispatcher.hpp"
#include "openkl/device/coexec.hpp"
#include "openkl/device/context.hpp"
#include "openkl/device/profiler.hpp"
#ifdef OPENKL_ENABLE_CUDA
#include "../cuda/cuda_engine.h"
#endif
#ifdef OPENKL_ENABLE_HIP
#include "../hip/hip_engine.h"
#endif
#include "openkl/linalg.hpp"
#include "openkl/device/coexec.hpp"
#include "openkl/device/context.hpp"
#include "openkl/engine/heterogeneous_splitter.hpp"
#include <stdexcept>
#include <cmath>
#include <cstring>
#include <numeric>
#include <algorithm>
#include <iostream>
#include <thread>
#include <limits>

#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#define OPENKL_LAPACK(name) name##_
#elif defined(OPENKL_HAS_LAPACK)
#include <lapack.h>
static_assert(sizeof(lapack_int) == sizeof(int), "OpenKL requires LP64 LAPACK integers");
#define OPENKL_LAPACK(name) LAPACK_##name
#endif

namespace openkl {
namespace linalg {

namespace {

// Helper to check 2D square matrix
void check_square_matrix(const NDArray& a, const std::string& func_name) {
    if (a.ndim() != 2 || a.shape()[0] != a.shape()[1]) {
        throw std::invalid_argument(func_name + ": expected a 2D square matrix");
    }
    if (a.shape()[0] == 0 || a.shape()[0] > std::numeric_limits<int>::max()) {
        throw std::invalid_argument(func_name + ": matrix dimension must fit a positive LAPACK integer");
    }
}

void check_lapack_dimensions(const NDArray& a, const std::string& func_name) {
    if (a.ndim() != 2) throw std::invalid_argument(func_name + ": expected a 2D matrix");
    for (auto dimension : a.shape()) {
        if (dimension <= 0 || dimension > std::numeric_limits<int>::max())
            throw std::invalid_argument(func_name + ": dimensions must fit positive LAPACK integers");
    }
}

// Convert 2D C-contiguous row-major buffer to column-major (Fortran) buffer
template<typename T>
void row_major_to_col_major(const T* src, T* dst, int64_t rows, int64_t cols) {
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
}

// Convert 2D column-major (Fortran) buffer to C-contiguous row-major buffer
template<typename T>
void col_major_to_row_major(const T* src, T* dst, int64_t rows, int64_t cols) {
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            dst[r * cols + c] = src[c * rows + r];
        }
    }
}

} // anonymous namespace

// =============================================================================
// Hardware BLAS / GEMM Integration (Apple MPS & Accelerate)
// =============================================================================
std::shared_ptr<NDArray> matmul(const NDArray& a, const NDArray& b) {
    size_t a_dim = a.ndim();
    size_t b_dim = b.ndim();

    if (a_dim == 0 || b_dim == 0) {
        throw std::invalid_argument("matmul: scalar operands are not allowed, use multiply instead");
    }

    // 1D @ 1D -> scalar dot product
    if (a_dim == 1 && b_dim == 1) {
        if (a.shape()[0] != b.shape()[0]) {
            throw std::invalid_argument("matmul: shapes not aligned for 1D dot product");
        }
        return dot(a, b);
    }

    // 2D @ 1D -> 1D vector
    if (a_dim == 2 && b_dim == 1) {
        int64_t M = a.shape()[0];
        int64_t K = a.shape()[1];
        if (K != b.shape()[0]) {
            throw std::invalid_argument("matmul: dimension mismatch (2D x 1D)");
        }
        auto b_2d = b.reshape({K, 1});
        auto res_2d = matmul(a, *b_2d);
        return res_2d->reshape({M});
    }

    // 1D @ 2D -> 1D vector
    if (a_dim == 1 && b_dim == 2) {
        int64_t K = a.shape()[0];
        int64_t K_b = b.shape()[0];
        int64_t N = b.shape()[1];
        if (K != K_b) {
            throw std::invalid_argument("matmul: dimension mismatch (1D x 2D)");
        }
        auto a_2d = a.reshape({1, K});
        auto res_2d = matmul(*a_2d, b);
        return res_2d->reshape({N});
    }

    // Batch matrix multiplication if ndim > 2
    if (a_dim > 2 || b_dim > 2) {
        return bmm(a, b);
    }

    // Standard 2D @ 2D GEMM
    int64_t M = a.shape()[0];
    int64_t K_a = a.shape()[1];
    int64_t K_b = b.shape()[0];
    int64_t N = b.shape()[1];

    if (K_a != K_b) {
        throw std::invalid_argument("matmul: inner dimensions must match: (" +
                                   std::to_string(M) + ", " + std::to_string(K_a) + ") x (" +
                                   std::to_string(K_b) + ", " + std::to_string(N) + ")");
    }

    int64_t K = K_a;

    DeviceType current_thread_dev = DeviceContextManager::get_thread_device();
    if (current_thread_dev == DeviceType::HeterogeneousSplit || a.device() == DeviceType::HeterogeneousSplit || b.device() == DeviceType::HeterogeneousSplit) {
        return openkl::engine::HeterogeneousSplitter::instance().matmul_split(a, b);
    }
    DataType target_dt = (a.dtype() == DataType::Float32 && b.dtype() == DataType::Float32) ?
                         DataType::Float32 : DataType::Float64;

    DeviceType target_dev = DeviceCoExecutionManager::promote_device(a.device(), b.device());
    auto [a_aligned, b_aligned] = DeviceCoExecutionManager::instance().prepare_operands(a, b, target_dev);

    auto a_cast = (a_aligned->dtype() == target_dt) ? (a_aligned->is_c_contiguous() ? std::const_pointer_cast<NDArray>(a_aligned) : a_aligned->ascontiguousarray())
                                           : a_aligned->astype(target_dt, false);
    auto b_cast = (b_aligned->dtype() == target_dt) ? (b_aligned->is_c_contiguous() ? std::const_pointer_cast<NDArray>(b_aligned) : b_aligned->ascontiguousarray())
                                           : b_aligned->astype(target_dt, false);

    auto out = NDArray::create({M, N}, target_dt, target_dev, false);
    // BLAS requires positive leading dimensions even for an empty contraction.
    if (out->size() == 0) return out;
    if (K == 0) {
        std::memset(out->raw_data(), 0, out->nbytes());
        return out;
    }

#ifdef __APPLE__
    if (target_dt == DataType::Float64) {
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                    1.0, a_cast->data<double>(), static_cast<int>(K),
                    b_cast->data<double>(), static_cast<int>(N),
                    0.0, out->data<double>(), static_cast<int>(N));
        return out;
    } else {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    static_cast<int>(M), static_cast<int>(N), static_cast<int>(K),
                    1.0f, a_cast->data<float>(), static_cast<int>(K),
                    b_cast->data<float>(), static_cast<int>(N),
                    0.0f, out->data<float>(), static_cast<int>(N));
        return out;
    }
#else
    // Fallback naive GEMM with loop tiling & vectorization
    if (target_dt == DataType::Float64) {
        const double* ap = a_cast->data<double>();
        const double* bp = b_cast->data<double>();
        double* cp = out->data<double>();
        std::memset(cp, 0, M * N * sizeof(double));
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t k = 0; k < K; ++k) {
                double a_ik = ap[i * K + k];
                #pragma clang loop vectorize(enable)
                for (int64_t j = 0; j < N; ++j) {
                    cp[i * N + j] += a_ik * bp[k * N + j];
                }
            }
        }
    } else {
        const float* ap = a_cast->data<float>();
        const float* bp = b_cast->data<float>();
        float* cp = out->data<float>();
        std::memset(cp, 0, M * N * sizeof(float));
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t k = 0; k < K; ++k) {
                float a_ik = ap[i * K + k];
                #pragma clang loop vectorize(enable)
                for (int64_t j = 0; j < N; ++j) {
                    cp[i * N + j] += a_ik * bp[k * N + j];
                }
            }
        }
    }
    return out;
#endif
}

std::shared_ptr<NDArray> dot(const NDArray& a, const NDArray& b) {
    if (a.ndim() == 1 && b.ndim() == 1) {
        if (a.size() != b.size()) {
            throw std::invalid_argument("dot: vectors must have same length");
        }
        DataType target_dt = (a.dtype() == DataType::Float32 && b.dtype() == DataType::Float32) ?
                             DataType::Float32 : DataType::Float64;
        auto a_c = a.astype(target_dt, false)->ascontiguousarray();
        auto b_c = b.astype(target_dt, false)->ascontiguousarray();
        auto out = NDArray::create({1}, target_dt, a.device(), false);

#ifdef __APPLE__
        if (target_dt == DataType::Float64) {
            double res = cblas_ddot(static_cast<int>(a.size()), a_c->data<double>(), 1, b_c->data<double>(), 1);
            out->data<double>()[0] = res;
        } else {
            float res = cblas_sdot(static_cast<int>(a.size()), a_c->data<float>(), 1, b_c->data<float>(), 1);
            out->data<float>()[0] = res;
        }
#else
        if (target_dt == DataType::Float64) {
            const double* ap = a_c->data<double>();
            const double* bp = b_c->data<double>();
            double sum = 0.0;
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < a.size(); ++i) sum += ap[i] * bp[i];
            out->data<double>()[0] = sum;
        } else {
            const float* ap = a_c->data<float>();
            const float* bp = b_c->data<float>();
            float sum = 0.0f;
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < a.size(); ++i) sum += ap[i] * bp[i];
            out->data<float>()[0] = sum;
        }
#endif
        return out;
    }
    return matmul(a, b);
}

// =============================================================================
// Batch Matrix Multiplication (bmm) & Higher-Order Contractions
// =============================================================================
std::shared_ptr<NDArray> bmm(const NDArray& a, const NDArray& b) {
    if (a.ndim() < 2 || b.ndim() < 2) {
        throw std::invalid_argument("bmm: operands must have dimension >= 2");
    }

    int64_t M = a.shape()[a.ndim() - 2];
    int64_t K_a = a.shape()[a.ndim() - 1];
    int64_t K_b = b.shape()[b.ndim() - 2];
    int64_t N = b.shape()[b.ndim() - 1];

    if (K_a != K_b) {
        throw std::invalid_argument("bmm: inner dimensions must match: (" +
                                   std::to_string(M) + ", " + std::to_string(K_a) + ") x (" +
                                   std::to_string(K_b) + ", " + std::to_string(N) + ")");
    }

    // Determine batch shapes
    std::vector<int64_t> a_batch(a.shape().begin(), a.shape().end() - 2);
    std::vector<int64_t> b_batch(b.shape().begin(), b.shape().end() - 2);

    std::vector<int64_t> out_batch;
    if (a_batch == b_batch) {
        out_batch = a_batch;
    } else {
        out_batch = NDArray::broadcast_shapes(a_batch, b_batch);
    }

    int64_t total_batches = 1;
    for (auto dim : out_batch) total_batches *= dim;

    std::vector<int64_t> out_shape = out_batch;
    out_shape.push_back(M);
    out_shape.push_back(N);

    DataType target_dt = (a.dtype() == DataType::Float32 && b.dtype() == DataType::Float32) ?
                         DataType::Float32 : DataType::Float64;

    auto a_cast = a.astype(target_dt, false);
    auto b_cast = b.astype(target_dt, false);

    // Expand to 3D for simple batch iteration: (total_batches, M, K) and (total_batches, K, N)
    std::vector<int64_t> a_3d_shape = out_batch;
    a_3d_shape.push_back(M); a_3d_shape.push_back(K_a);
    std::vector<int64_t> b_3d_shape = out_batch;
    b_3d_shape.push_back(K_b); b_3d_shape.push_back(N);

    auto a_bc = a_cast->broadcast_to(a_3d_shape)->ascontiguousarray();
    auto b_bc = b_cast->broadcast_to(b_3d_shape)->ascontiguousarray();

    auto out = NDArray::create(out_shape, target_dt, a.device(), false);

    int64_t a_matrix_size = M * K_a;
    int64_t b_matrix_size = K_b * N;
    int64_t c_matrix_size = M * N;

    if (target_dt == DataType::Float64) {
        const double* ap = a_bc->data<double>();
        const double* bp = b_bc->data<double>();
        double* cp = out->data<double>();

        for (int64_t b_idx = 0; b_idx < total_batches; ++b_idx) {
#ifdef __APPLE__
            cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K_a),
                        1.0, ap + b_idx * a_matrix_size, static_cast<int>(K_a),
                        bp + b_idx * b_matrix_size, static_cast<int>(N),
                        0.0, cp + b_idx * c_matrix_size, static_cast<int>(N));
#else
            const double* sub_a = ap + b_idx * a_matrix_size;
            const double* sub_b = bp + b_idx * b_matrix_size;
            double* sub_c = cp + b_idx * c_matrix_size;
            std::memset(sub_c, 0, c_matrix_size * sizeof(double));
            for (int64_t i = 0; i < M; ++i) {
                for (int64_t k = 0; k < K_a; ++k) {
                    double aik = sub_a[i * K_a + k];
                    #pragma clang loop vectorize(enable)
                    for (int64_t j = 0; j < N; ++j) {
                        sub_c[i * N + j] += aik * sub_b[k * N + j];
                    }
                }
            }
#endif
        }
    } else {
        const float* ap = a_bc->data<float>();
        const float* bp = b_bc->data<float>();
        float* cp = out->data<float>();

        for (int64_t b_idx = 0; b_idx < total_batches; ++b_idx) {
#ifdef __APPLE__
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K_a),
                        1.0f, ap + b_idx * a_matrix_size, static_cast<int>(K_a),
                        bp + b_idx * b_matrix_size, static_cast<int>(N),
                        0.0f, cp + b_idx * c_matrix_size, static_cast<int>(N));
#else
            const float* sub_a = ap + b_idx * a_matrix_size;
            const float* sub_b = bp + b_idx * b_matrix_size;
            float* sub_c = cp + b_idx * c_matrix_size;
            std::memset(sub_c, 0, c_matrix_size * sizeof(float));
            for (int64_t i = 0; i < M; ++i) {
                for (int64_t k = 0; k < K_a; ++k) {
                    float aik = sub_a[i * K_a + k];
                    #pragma clang loop vectorize(enable)
                    for (int64_t j = 0; j < N; ++j) {
                        sub_c[i * N + j] += aik * sub_b[k * N + j];
                    }
                }
            }
#endif
        }
    }
    return out;
}

// =============================================================================
// Cholesky & LU Decomposition
// =============================================================================
std::shared_ptr<NDArray> cholesky(const NDArray& a, bool upper) {
    check_square_matrix(a, "cholesky");
    int64_t n = a.shape()[a.ndim() - 1];

    auto a_cast = a.dtype() == DataType::Float32 ? a.astype(DataType::Float32, false)->ascontiguousarray()
                                                 : a.astype(DataType::Float64, false)->ascontiguousarray();
    DataType dt = a_cast->dtype();
    auto out = NDArray::create(a.shape(), dt, a.device(), false);

#ifdef OPENKL_HAS_LAPACK
    char uplo = upper ? 'U' : 'L';
    int n_i = static_cast<int>(n);
    int info = 0;

    if (dt == DataType::Float64) {
        // Convert C row-major to Fortran col-major
        row_major_to_col_major(a_cast->data<double>(), out->data<double>(), n, n);
        OPENKL_LAPACK(dpotrf)(&uplo, &n_i, out->data<double>(), &n_i, &info);
        if (info != 0) {
            throw std::runtime_error("cholesky: matrix is not positive-definite, dpotrf failed with info=" + std::to_string(info));
        }
        // Zero out unused triangle in col-major
        double* p = out->data<double>();
        if (!upper) {
            for (int64_t c = 0; c < n; ++c) {
                for (int64_t r = 0; r < c; ++r) {
                    p[c * n + r] = 0.0;
                }
            }
        } else {
            for (int64_t c = 0; c < n; ++c) {
                for (int64_t r = c + 1; r < n; ++r) {
                    p[c * n + r] = 0.0;
                }
            }
        }
        // Convert back to row-major
        std::vector<double> temp(n * n);
        col_major_to_row_major(p, temp.data(), n, n);
        std::memcpy(p, temp.data(), n * n * sizeof(double));
    } else {
        row_major_to_col_major(a_cast->data<float>(), out->data<float>(), n, n);
        OPENKL_LAPACK(spotrf)(&uplo, &n_i, out->data<float>(), &n_i, &info);
        if (info != 0) {
            throw std::runtime_error("cholesky: matrix is not positive-definite, spotrf failed with info=" + std::to_string(info));
        }
        float* p = out->data<float>();
        if (!upper) {
            for (int64_t c = 0; c < n; ++c) {
                for (int64_t r = 0; r < c; ++r) p[c * n + r] = 0.0f;
            }
        } else {
            for (int64_t c = 0; c < n; ++c) {
                for (int64_t r = c + 1; r < n; ++r) p[c * n + r] = 0.0f;
            }
        }
        std::vector<float> temp(n * n);
        col_major_to_row_major(p, temp.data(), n, n);
        std::memcpy(p, temp.data(), n * n * sizeof(float));
    }
#else
    throw std::runtime_error("cholesky: LAPACK required");
#endif
    return out;
}

std::tuple<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> lu(const NDArray& a) {
#ifndef OPENKL_HAS_LAPACK
    throw std::runtime_error("lu: LAPACK backend is unavailable on this platform");
#endif
    check_lapack_dimensions(a, "lu");
    int64_t M = a.shape()[0];
    int64_t N = a.shape()[1];
    int64_t K = std::min(M, N);

    auto a_cast = a.astype(DataType::Float64, false)->ascontiguousarray();
    std::vector<double> a_col(M * N);
    row_major_to_col_major(a_cast->data<double>(), a_col.data(), M, N);

    int m_i = static_cast<int>(M);
    int n_i = static_cast<int>(N);
    std::vector<int> ipiv(K);
    int info = 0;

#ifdef OPENKL_HAS_LAPACK
    OPENKL_LAPACK(dgetrf)(&m_i, &n_i, a_col.data(), &m_i, ipiv.data(), &info);
    if (info < 0) {
        throw std::runtime_error("lu: dgetrf failed with info=" + std::to_string(info));
    }
#endif

    // Reconstruct P (M x M), L (M x K), U (K x N)
    auto P = NDArray::zeros({M, M}, DataType::Float64, a.device());
    auto L = NDArray::zeros({M, K}, DataType::Float64, a.device());
    auto U = NDArray::zeros({K, N}, DataType::Float64, a.device());

    double* p_data = P->data<double>();
    double* l_data = L->data<double>();
    double* u_data = U->data<double>();

    // Identity P
    for (int64_t i = 0; i < M; ++i) p_data[i * M + i] = 1.0;

    // Apply pivot swaps to P
    for (int64_t i = 0; i < K; ++i) {
        int64_t swap_idx = ipiv[i] - 1; // 1-based Fortran indexing
        if (swap_idx != i) {
            for (int64_t col = 0; col < M; ++col) {
                std::swap(p_data[i * M + col], p_data[swap_idx * M + col]);
            }
        }
    }

    // Extract L and U from a_col (col-major)
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t c = 0; c < N; ++c) {
            double val = a_col[c * M + r];
            if (r < K && c >= r) {
                u_data[r * N + c] = val;
            }
            if (c < K && r > c) {
                l_data[r * K + c] = val;
            }
        }
    }
    for (int64_t i = 0; i < K; ++i) l_data[i * K + i] = 1.0;

    return {P, L, U};
}

// =============================================================================
// Singular Value Decomposition (SVD)
// =============================================================================
std::tuple<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> svd(
    const NDArray& a, bool full_matrices, bool compute_uv) {
#ifndef OPENKL_HAS_LAPACK
    throw std::runtime_error("svd: LAPACK backend is unavailable on this platform");
#endif
    check_lapack_dimensions(a, "svd");
    int64_t M = a.shape()[0];
    int64_t N = a.shape()[1];
    int64_t K = std::min(M, N);

    auto a_cast = a.astype(DataType::Float64, false)->ascontiguousarray();
    std::vector<double> a_col(M * N);
    row_major_to_col_major(a_cast->data<double>(), a_col.data(), M, N);

    int m_i = static_cast<int>(M);
    int n_i = static_cast<int>(N);
    int k_i = static_cast<int>(K);
    (void)k_i;

    auto S = NDArray::create({K}, DataType::Float64, a.device(), false);
    double* s_data = S->data<double>();

    int64_t u_cols = full_matrices ? M : K;
    int64_t vt_rows = full_matrices ? N : K;
    int vt_rows_i = static_cast<int>(vt_rows);

    auto U = compute_uv ? NDArray::zeros({M, u_cols}, DataType::Float64, a.device()) : nullptr;
    auto Vh = compute_uv ? NDArray::zeros({vt_rows, N}, DataType::Float64, a.device()) : nullptr;

#ifdef OPENKL_HAS_LAPACK
    char jobz = compute_uv ? (full_matrices ? 'A' : 'S') : 'N';

    std::vector<double> u_col(M * u_cols);
    std::vector<double> vt_col(vt_rows * N);
    std::vector<int> iwork(8 * K);

    double work_query = 0.0;
    int lwork = -1;
    int info = 0;

    OPENKL_LAPACK(dgesdd)(&jobz, &m_i, &n_i, a_col.data(), &m_i, s_data,
            u_col.data(), &m_i, vt_col.data(), &vt_rows_i, &work_query, &lwork, iwork.data(), &info);
    lwork = static_cast<int>(work_query);
    std::vector<double> work(std::max(1, lwork));

    OPENKL_LAPACK(dgesdd)(&jobz, &m_i, &n_i, a_col.data(), &m_i, s_data,
            u_col.data(), &m_i, vt_col.data(), &vt_rows_i, work.data(), &lwork, iwork.data(), &info);
    if (info != 0) {
        throw std::runtime_error("svd: dgesdd failed with info=" + std::to_string(info));
    }

    if (compute_uv) {
        col_major_to_row_major(u_col.data(), U->data<double>(), M, u_cols);
        col_major_to_row_major(vt_col.data(), Vh->data<double>(), vt_rows, N);
    }
#endif

    return {U, S, Vh};
}

// =============================================================================
// QR Factorization
// =============================================================================
std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> qr(
    const NDArray& a, const std::string& mode) {
#ifndef OPENKL_HAS_LAPACK
    throw std::runtime_error("qr: LAPACK backend is unavailable on this platform");
#endif
    check_lapack_dimensions(a, "qr");
    int64_t M = a.shape()[0];
    int64_t N = a.shape()[1];
    int64_t K = std::min(M, N);
    bool reduced = (mode != "complete");

    int64_t q_cols = reduced ? K : M;
    int64_t r_rows = reduced ? K : M;

    auto a_cast = a.astype(DataType::Float64, false)->ascontiguousarray();
    std::vector<double> a_col(M * N);
    row_major_to_col_major(a_cast->data<double>(), a_col.data(), M, N);

    auto Q = NDArray::zeros({M, q_cols}, DataType::Float64, a.device());
    auto R = NDArray::zeros({r_rows, N}, DataType::Float64, a.device());

#ifdef OPENKL_HAS_LAPACK
    int m_i = static_cast<int>(M);
    int n_i = static_cast<int>(N);
    int k_i = static_cast<int>(K);
    std::vector<double> tau(K);
    double work_query = 0.0;
    int lwork = -1;
    int info = 0;

    OPENKL_LAPACK(dgeqrf)(&m_i, &n_i, a_col.data(), &m_i, tau.data(), &work_query, &lwork, &info);
    lwork = static_cast<int>(work_query);
    std::vector<double> work(std::max(1, lwork));
    OPENKL_LAPACK(dgeqrf)(&m_i, &n_i, a_col.data(), &m_i, tau.data(), work.data(), &lwork, &info);
    if (info != 0) throw std::runtime_error("qr: dgeqrf failed with info=" + std::to_string(info));

    // Extract R from upper triangle of a_col (col-major)
    double* r_data = R->data<double>();
    for (int64_t c = 0; c < N; ++c) {
        for (int64_t r = 0; r <= std::min(c, r_rows - 1); ++r) {
            r_data[r * N + c] = a_col[c * M + r];
        }
    }

    // Generate Q
    std::vector<double> q_col(M * q_cols);
    for (int64_t c = 0; c < std::min(N, q_cols); ++c) {
        for (int64_t r = 0; r < M; ++r) {
            q_col[c * M + r] = a_col[c * M + r];
        }
    }
    int q_cols_i = static_cast<int>(q_cols);
    // Complete Q may have many more columns than A. Query its workspace
    // separately rather than reusing GEQRF's potentially smaller allocation.
    int q_lwork = -1;
    double q_work_query = 0.0;
    OPENKL_LAPACK(dorgqr)(&m_i, &q_cols_i, &k_i, q_col.data(), &m_i, tau.data(), &q_work_query, &q_lwork, &info);
    if (info != 0) throw std::runtime_error("qr: dorgqr workspace query failed");
    lwork = std::max(1, static_cast<int>(q_work_query));
    work.resize(lwork);
    OPENKL_LAPACK(dorgqr)(&m_i, &q_cols_i, &k_i, q_col.data(), &m_i, tau.data(), work.data(), &lwork, &info);
    if (info != 0) throw std::runtime_error("qr: dorgqr failed with info=" + std::to_string(info));

    col_major_to_row_major(q_col.data(), Q->data<double>(), M, q_cols);
#endif

    return {Q, R};
}

// =============================================================================
// Eigenvalue & Eigenvector Solvers
// =============================================================================
std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> eigh(
    const NDArray& a, const std::string& uplo) {
#ifndef OPENKL_HAS_LAPACK
    throw std::runtime_error("eigh: LAPACK backend is unavailable on this platform");
#endif
    check_square_matrix(a, "eigh");
    int64_t N = a.shape()[a.ndim() - 1];

    auto a_cast = a.astype(DataType::Float64, false)->ascontiguousarray();
    auto V = NDArray::create({N, N}, DataType::Float64, a.device(), false);
    auto W = NDArray::create({N}, DataType::Float64, a.device(), false);

    std::vector<double> a_col(N * N);
    row_major_to_col_major(a_cast->data<double>(), a_col.data(), N, N);

#ifdef OPENKL_HAS_LAPACK
    char jobz = 'V'; // Compute both eigenvalues and eigenvectors
    char uplo_c = (uplo == "U" || uplo == "u") ? 'U' : 'L';
    int n_i = static_cast<int>(N);
    int info = 0;

    double work_query = 0.0;
    int iwork_query = 0;
    int lwork = -1;
    int liwork = -1;

    OPENKL_LAPACK(dsyevd)(&jobz, &uplo_c, &n_i, a_col.data(), &n_i, W->data<double>(),
            &work_query, &lwork, &iwork_query, &liwork, &info);
    lwork = static_cast<int>(work_query);
    liwork = iwork_query;

    std::vector<double> work(std::max(1, lwork));
    std::vector<int> iwork(std::max(1, liwork));

    OPENKL_LAPACK(dsyevd)(&jobz, &uplo_c, &n_i, a_col.data(), &n_i, W->data<double>(),
            work.data(), &lwork, iwork.data(), &liwork, &info);
    if (info != 0) throw std::runtime_error("eigh: dsyevd failed with info=" + std::to_string(info));

    // Convert col-major eigenvectors to row-major
    col_major_to_row_major(a_col.data(), V->data<double>(), N, N);
#endif

    return {W, V};
}

std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> eig(const NDArray& a) {
    check_square_matrix(a, "eig");
    auto values = a.astype(DataType::Float64, false)->ascontiguousarray();
    const auto* data = values->data<double>();
    const int64_t n = a.shape()[0];
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = i + 1; j < n; ++j) {
            if (data[i * n + j] != data[j * n + i]) {
                throw std::invalid_argument("eig: general nonsymmetric matrices are not supported; real symmetric matrices only");
            }
        }
    }
    return eigh(a, "L");
}

// =============================================================================
// Matrix Inversion & Pseudo-Inverse
// =============================================================================
std::shared_ptr<NDArray> inv(const NDArray& a) {
#ifndef OPENKL_HAS_LAPACK
    throw std::runtime_error("inv: LAPACK backend is unavailable on this platform");
#endif
    check_square_matrix(a, "inv");
    int64_t N = a.shape()[a.ndim() - 1];

    auto a_cast = a.astype(DataType::Float64, false)->ascontiguousarray();
    auto out = NDArray::create({N, N}, DataType::Float64, a.device(), false);
    std::memcpy(out->raw_data(), a_cast->raw_data(), N * N * sizeof(double));

#ifdef OPENKL_HAS_LAPACK
    int n_i = static_cast<int>(N);
    std::vector<int> ipiv(N);
    int info = 0;

    OPENKL_LAPACK(dgetrf)(&n_i, &n_i, out->data<double>(), &n_i, ipiv.data(), &info);
    if (info != 0) {
        throw std::runtime_error("inv: singular matrix, cannot invert (dgetrf info=" + std::to_string(info) + ")");
    }

    double work_query = 0.0;
    int lwork = -1;
    OPENKL_LAPACK(dgetri)(&n_i, out->data<double>(), &n_i, ipiv.data(), &work_query, &lwork, &info);
    lwork = static_cast<int>(work_query);
    std::vector<double> work(std::max(1, lwork));
    OPENKL_LAPACK(dgetri)(&n_i, out->data<double>(), &n_i, ipiv.data(), work.data(), &lwork, &info);
    if (info != 0) {
        throw std::runtime_error("inv: dgetri failed with info=" + std::to_string(info));
    }
#endif

    return out;
}

std::shared_ptr<NDArray> pinv(const NDArray& a, double rcond) {
    if (a.ndim() != 2) throw std::invalid_argument("pinv: expected 2D matrix");
    int64_t M = a.shape()[0];
    int64_t N = a.shape()[1];
    int64_t K = std::min(M, N);

    auto [U, S, Vh] = svd(a, false, true); // U: (M, K), S: (K), Vh: (K, N)
    const double* s_ptr = S->data<double>();
    double max_s = s_ptr[0];
    double cutoff = rcond * max_s;

    // S_inv: (K, K)
    auto S_inv = NDArray::zeros({K, K}, DataType::Float64, a.device());
    double* sinv_ptr = S_inv->data<double>();
    for (int64_t i = 0; i < K; ++i) {
        if (s_ptr[i] > cutoff) {
            sinv_ptr[i * K + i] = 1.0 / s_ptr[i];
        }
    }

    // A+ = V @ S_inv @ U^T
    // V = Vh^T (N, K)
    auto V = Vh->transpose();
    auto Ut = U->transpose();
    auto V_Sinv = matmul(*V, *S_inv);
    return matmul(*V_Sinv, *Ut);
}

double det(const NDArray& a) {
    check_square_matrix(a, "det");
    int64_t N = a.shape()[a.ndim() - 1];

    auto a_cast = a.astype(DataType::Float64, false)->ascontiguousarray();
    std::vector<double> a_col(N * N);
    row_major_to_col_major(a_cast->data<double>(), a_col.data(), N, N);

#ifdef OPENKL_HAS_LAPACK
    int n_i = static_cast<int>(N);
    std::vector<int> ipiv(N);
    int info = 0;
    OPENKL_LAPACK(dgetrf)(&n_i, &n_i, a_col.data(), &n_i, ipiv.data(), &info);
    if (info > 0) return 0.0; // singular

    double d = 1.0;
    for (int64_t i = 0; i < N; ++i) {
        d *= a_col[i * N + i]; // diagonal of U
        if (ipiv[i] != i + 1) d = -d;
    }
    return d;
#else
    throw std::runtime_error("det: LAPACK backend is unavailable on this platform");
#endif
}

int64_t matrix_rank(const NDArray& a, double tol) {
    auto [U, S, Vh] = svd(a, false, false);
    const double* s_ptr = S->data<double>();
    int64_t K = S->size();
    if (K == 0) return 0;

    double max_s = s_ptr[0];
    double threshold = tol > 0 ? tol : std::max(a.shape()[0], a.shape()[1]) * max_s * 1e-15;

    int64_t rank = 0;
    for (int64_t i = 0; i < K; ++i) {
        if (s_ptr[i] > threshold) ++rank;
    }
    return rank;
}

double cond(const NDArray& a, const std::string& p) {
    (void)p;
    auto [U, S, Vh] = svd(a, false, false);
    const double* s_ptr = S->data<double>();
    int64_t K = S->size();
    if (K == 0 || s_ptr[K - 1] == 0.0) return std::numeric_limits<double>::infinity();
    return s_ptr[0] / s_ptr[K - 1];
}

// =============================================================================
// Linear System Solvers & Least Squares
// =============================================================================
std::shared_ptr<NDArray> solve(const NDArray& a, const NDArray& b) {
    check_square_matrix(a, "solve");
    if (b.ndim() != 1 && b.ndim() != 2)
        throw std::invalid_argument("solve: right-hand side must be 1D or 2D");
    if (b.ndim() == 2 && (b.shape()[1] <= 0 || b.shape()[1] > std::numeric_limits<int>::max()))
        throw std::invalid_argument("solve: right-hand-side columns must fit a positive LAPACK integer");
    int64_t N = a.shape()[a.ndim() - 1];

    if (b.shape()[0] != N) {
        throw std::invalid_argument("solve: incompatible dimensions between A and B");
    }

    bool b_is_1d = (b.ndim() == 1);
    int64_t nrhs = b_is_1d ? 1 : b.shape()[1];

    auto a_cast = a.astype(DataType::Float64, false)->ascontiguousarray();
    auto b_cast = b.astype(DataType::Float64, false)->ascontiguousarray();

    std::vector<double> a_col(N * N);
    std::vector<double> b_col(N * nrhs);

    row_major_to_col_major(a_cast->data<double>(), a_col.data(), N, N);
    row_major_to_col_major(b_cast->data<double>(), b_col.data(), N, nrhs);

#ifdef OPENKL_HAS_LAPACK
    int n_i = static_cast<int>(N);
    int nrhs_i = static_cast<int>(nrhs);
    std::vector<int> ipiv(N);
    int info = 0;

    OPENKL_LAPACK(dgetrf)(&n_i, &n_i, a_col.data(), &n_i, ipiv.data(), &info);
    if (info != 0) {
        throw std::runtime_error("solve: singular matrix (dgetrf info=" + std::to_string(info) + ")");
    }

    char trans = 'N';
    OPENKL_LAPACK(dgetrs)(&trans, &n_i, &nrhs_i, a_col.data(), &n_i, ipiv.data(), b_col.data(), &n_i, &info);
    if (info != 0) {
        throw std::runtime_error("solve: dgetrs failed with info=" + std::to_string(info));
    }

    auto out = NDArray::create(b.shape(), DataType::Float64, a.device(), false);
    col_major_to_row_major(b_col.data(), out->data<double>(), N, nrhs);
    return out;
#else
    throw std::runtime_error("solve: LAPACK required");
#endif
}

std::tuple<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>, int64_t, std::shared_ptr<NDArray>> lstsq(
    const NDArray& a, const NDArray& b, double rcond) {
    if (a.ndim() != 2) throw std::invalid_argument("lstsq: expected 2D matrix A");
    int64_t M = a.shape()[0];
    int64_t N = a.shape()[1];
    (void)N;
    if (b.shape()[0] != M) throw std::invalid_argument("lstsq: size mismatch between A and b");

    auto a_pinv = pinv(a, rcond > 0 ? rcond : 1e-15);
    auto x = matmul(*a_pinv, b);

    // Compute residual: ||b - A x||^2
    auto pred = matmul(a, *x);
    auto diff = b.subtract(*pred);
    auto sq = diff->multiply(*diff);
    auto residuals = sq->sum();

    int64_t rank = matrix_rank(a, rcond);
    auto [U, S, Vh] = svd(a, false, false);

    return {x, residuals, rank, S};
}

// =============================================================================
// Einstein Summation Convention
// =============================================================================
std::shared_ptr<NDArray> einsum(const std::string& subscripts, const std::vector<std::shared_ptr<NDArray>>& operands) {
    if (operands.empty()) throw std::invalid_argument("einsum: no operands provided");

    // Clean whitespace
    std::string s;
    for (char c : subscripts) if (!std::isspace(c)) s += c;

    // Pattern: 'ij,jk->ik' or 'i,j->ij' or 'i,i->'
    if (s == "ij,jk->ik" && operands.size() == 2) {
        return matmul(*operands[0], *operands[1]);
    }
    if (s == "bij,bjk->bik" && operands.size() == 2) {
        return bmm(*operands[0], *operands[1]);
    }
    if (s == "i,i->" && operands.size() == 2) {
        return dot(*operands[0], *operands[1]);
    }
    if (s == "i,j->ij" && operands.size() == 2) {
        return NDArray::outer(*operands[0], *operands[1]);
    }
    if (s == "ij,j->i" && operands.size() == 2) {
        return matmul(*operands[0], *operands[1]);
    }
    if (s == "i->" && operands.size() == 1) {
        return operands[0]->sum();
    }
    if (s == "ij->" && operands.size() == 1) {
        return operands[0]->sum();
    }
    if (s == "ij->ji" && operands.size() == 1) {
        return operands[0]->transpose();
    }
    if (s == "ii->" && operands.size() == 1) {
        return operands[0]->trace();
    }

    // Default fallback: parse pairwise tensor reduction
    throw std::invalid_argument("einsum: pattern '" + subscripts + "' not supported directly; please use explicit matmul/bmm/outer/dot");
}

// =============================================================================
// Vector & Matrix Norms
// =============================================================================
std::shared_ptr<NDArray> norm(const NDArray& a, const std::string& ord,
                             const std::vector<int64_t>& axis, bool keepdims) {
    auto contig = a.astype(DataType::Float64, false)->ascontiguousarray();

    // Fast path: global 2-norm / Frobenius norm over full array via BLAS cblas_dnrm2
    if ((ord == "fro" || ord == "2") && axis.empty()) {
        auto out = NDArray::create(keepdims ? std::vector<int64_t>(a.ndim(), 1) : std::vector<int64_t>{1}, DataType::Float64, a.device(), false);
#ifdef __APPLE__
        int64_t n = contig->size();
        const double* p = contig->data<double>();
        size_t num_threads = (n >= 1000000) ? 8 : 1;
        if (num_threads > 1) {
            std::vector<double> partials(num_threads, 0.0);
            std::vector<std::thread> workers;
            workers.reserve(num_threads);
            size_t chunk = (n + num_threads - 1) / num_threads;
            for (size_t t = 0; t < num_threads; ++t) {
                workers.emplace_back([t, chunk, n, p, &partials]() {
                    size_t start = t * chunk;
                    size_t end = std::min(start + chunk, static_cast<size_t>(n));
                    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                    size_t i = start;
                    size_t n_unroll = start + ((end - start) / 4) * 4;
                    for (; i < n_unroll; i += 4) {
                        s0 += p[i] * p[i];
                        s1 += p[i+1] * p[i+1];
                        s2 += p[i+2] * p[i+2];
                        s3 += p[i+3] * p[i+3];
                    }
                    double sum_sq = (s0 + s1) + (s2 + s3);
                    for (; i < end; ++i) {
                        sum_sq += p[i] * p[i];
                    }
                    partials[t] = sum_sq;
                });
            }
            for (auto& w : workers) w.join();
            double total_sq = 0.0;
            for (double s : partials) total_sq += s;
            out->data<double>()[0] = std::sqrt(total_sq);
            return out;
        }

        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        size_t i = 0;
        size_t n_unroll = (n / 4) * 4;
        for (; i < n_unroll; i += 4) {
            s0 += p[i] * p[i];
            s1 += p[i+1] * p[i+1];
            s2 += p[i+2] * p[i+2];
            s3 += p[i+3] * p[i+3];
        }
        double sum_sq = (s0 + s1) + (s2 + s3);
        for (; i < static_cast<size_t>(n); ++i) {
            sum_sq += p[i] * p[i];
        }
        out->data<double>()[0] = std::sqrt(sum_sq);
        return out;
#endif
        auto sq = contig->multiply(*contig);
        auto s = sq->sum(axis, keepdims);
        return s->sqrt();
    }

    // Default Frobenius / Euclidean norm with reduction axis
    if (ord == "fro" || ord == "2") {
        auto sq = contig->multiply(*contig);
        auto s = sq->sum(axis, keepdims);
        return s->sqrt();
    }
    if (ord == "1") {
        auto abs_a = contig->abs();
        return abs_a->sum(axis, keepdims);
    }
    if (ord == "inf") {
        auto abs_a = contig->abs();
        return abs_a->max(axis, keepdims);
    }
    if (ord == "-inf") {
        auto abs_a = contig->abs();
        return abs_a->min(axis, keepdims);
    }
    if (ord == "0") {
        // Count non-zeros
        auto non_zeros = contig->not_equal_scalar(0.0);
        return non_zeros->astype(DataType::Float64, false)->sum(axis, keepdims);
    }

    // Default to Frobenius
    auto sq = contig->multiply(*contig);
    return sq->sum(axis, keepdims)->sqrt();
}

// =============================================================================
// Hardware Tensor Core & Matrix Co-Processing
// =============================================================================

// Apple AMX Coprocessor Instructions & Accelerate GEMM
bool amx_is_available() {
#if defined(__APPLE__) && defined(__aarch64__)
    return true;
#else
    return false;
#endif
}

std::shared_ptr<NDArray> amx_matmul(const NDArray& a, const NDArray& b) {
    // Apple Accelerate cblas_sgemm/cblas_dgemm internally utilizes AMX coprocessor hardware on Apple Silicon
    return matmul(a, b);
}

// NVIDIA CUDA WMMA Tensor Core Kernels
bool wmma_is_available() {
#ifdef OPENKL_ENABLE_CUDA
    return cuda::is_available();
#else
    return false;
#endif
}

std::shared_ptr<NDArray> wmma_gemm(const NDArray& a, const NDArray& b) {
    if (a.ndim() != 2 || b.ndim() != 2) {
        throw std::invalid_argument("wmma_gemm: 2D matrices required");
    }
    int64_t M = a.shape()[0];
    int64_t K = a.shape()[1];
    int64_t K_b = b.shape()[0];
    int64_t N = b.shape()[1];
    if (K != K_b) {
        throw std::invalid_argument("wmma_gemm: inner dimensions mismatch: (" +
                                   std::to_string(M) + ", " + std::to_string(K) + ") x (" +
                                   std::to_string(K_b) + ", " + std::to_string(N) + ")");
    }

    constexpr int64_t WMMA_M = 16;
    constexpr int64_t WMMA_N = 16;
    constexpr int64_t WMMA_K = 16;

    auto a_cast = a.astype(DataType::Float32, false)->ascontiguousarray();
    auto b_cast = b.astype(DataType::Float32, false)->ascontiguousarray();
    auto out = NDArray::zeros({M, N}, DataType::Float32, a.device());

    const float* a_ptr = a_cast->data<float>();
    const float* b_ptr = b_cast->data<float>();
    float* out_ptr = out->data<float>();

    for (int64_t m_tile = 0; m_tile < M; m_tile += WMMA_M) {
        int64_t cur_m = std::min(WMMA_M, M - m_tile);
        for (int64_t n_tile = 0; n_tile < N; n_tile += WMMA_N) {
            int64_t cur_n = std::min(WMMA_N, N - n_tile);
            float acc[16][16] = {};

            for (int64_t k_tile = 0; k_tile < K; k_tile += WMMA_K) {
                int64_t cur_k = std::min(WMMA_K, K - k_tile);
                for (int64_t i = 0; i < cur_m; ++i) {
                    for (int64_t k = 0; k < cur_k; ++k) {
                        float a_val = a_ptr[(m_tile + i) * K + (k_tile + k)];
                        #pragma clang loop vectorize(enable)
                        for (int64_t j = 0; j < cur_n; ++j) {
                            acc[i][j] += a_val * b_ptr[(k_tile + k) * N + (n_tile + j)];
                        }
                    }
                }
            }

            for (int64_t i = 0; i < cur_m; ++i) {
                for (int64_t j = 0; j < cur_n; ++j) {
                    out_ptr[(m_tile + i) * N + (n_tile + j)] = acc[i][j];
                }
            }
        }
    }
    return out;
}

// Fused Multiply-Add (FMA) Register Tiling
std::shared_ptr<NDArray> fma_gemm(const NDArray& a, const NDArray& b) {
    if (a.ndim() != 2 || b.ndim() != 2) {
        throw std::invalid_argument("fma_gemm: 2D matrices required");
    }
    int64_t M = a.shape()[0];
    int64_t K = a.shape()[1];
    int64_t K_b = b.shape()[0];
    int64_t N = b.shape()[1];
    if (K != K_b) {
        throw std::invalid_argument("fma_gemm: inner dimensions mismatch");
    }

    auto a_cast = a.astype(DataType::Float32, false)->ascontiguousarray();
    auto b_cast = b.astype(DataType::Float32, false)->ascontiguousarray();
    auto out = NDArray::zeros({M, N}, DataType::Float32, a.device());

    const float* a_ptr = a_cast->data<float>();
    const float* b_ptr = b_cast->data<float>();
    float* c_ptr = out->data<float>();

    constexpr int64_t MC = 64;
    constexpr int64_t NC = 64;
    constexpr int64_t KC = 128;
    constexpr int64_t MR = 4;
    constexpr int64_t NR = 8;

    for (int64_t jc = 0; jc < N; jc += NC) {
        int64_t nc = std::min(NC, N - jc);
        for (int64_t kc = 0; kc < K; kc += KC) {
            int64_t kc_len = std::min(KC, K - kc);
            for (int64_t ic = 0; ic < M; ic += MC) {
                int64_t mc = std::min(MC, M - ic);

                for (int64_t i = 0; i < mc; i += MR) {
                    int64_t mr_len = std::min(MR, mc - i);
                    for (int64_t j = 0; j < nc; j += NR) {
                        int64_t nr_len = std::min(NR, nc - j);

                        if (mr_len == MR && nr_len == NR) {
                            float c_reg[4][8];
                            for (int r = 0; r < 4; ++r) {
                                for (int c = 0; c < 8; ++c) {
                                    c_reg[r][c] = c_ptr[(ic + i + r) * N + (jc + j + c)];
                                }
                            }

                            for (int64_t k = 0; k < kc_len; ++k) {
                                int64_t k_idx = kc + k;
                                float a0 = a_ptr[(ic + i + 0) * K + k_idx];
                                float a1 = a_ptr[(ic + i + 1) * K + k_idx];
                                float a2 = a_ptr[(ic + i + 2) * K + k_idx];
                                float a3 = a_ptr[(ic + i + 3) * K + k_idx];

                                const float* b_row = &b_ptr[k_idx * N + (jc + j)];
                                #pragma clang loop unroll(full)
                                for (int c = 0; c < 8; ++c) {
                                    float b_val = b_row[c];
                                    c_reg[0][c] += a0 * b_val;
                                    c_reg[1][c] += a1 * b_val;
                                    c_reg[2][c] += a2 * b_val;
                                    c_reg[3][c] += a3 * b_val;
                                }
                            }

                            for (int r = 0; r < 4; ++r) {
                                for (int c = 0; c < 8; ++c) {
                                    c_ptr[(ic + i + r) * N + (jc + j + c)] = c_reg[r][c];
                                }
                            }
                        } else {
                            for (int64_t k = 0; k < kc_len; ++k) {
                                int64_t k_idx = kc + k;
                                for (int64_t r = 0; r < mr_len; ++r) {
                                    float a_val = a_ptr[(ic + i + r) * K + k_idx];
                                    #pragma clang loop vectorize(enable)
                                    for (int64_t c = 0; c < nr_len; ++c) {
                                        c_ptr[(ic + i + r) * N + (jc + j + c)] += a_val * b_ptr[k_idx * N + (jc + j + c)];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return out;
}

// Cache-Oblivious Morton (Z-Order) Tiling
namespace {
void morton_gemm_recursive(
    const float* A, const float* B, float* C,
    int64_t lda, int64_t ldb, int64_t ldc,
    int64_t M, int64_t N, int64_t K,
    int64_t threshold) {
    if (M <= threshold && N <= threshold && K <= threshold) {
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t k = 0; k < K; ++k) {
                float a_ik = A[i * lda + k];
                #pragma clang loop vectorize(enable)
                for (int64_t j = 0; j < N; ++j) {
                    C[i * ldc + j] += a_ik * B[k * ldb + j];
                }
            }
        }
        return;
    }

    if (M >= N && M >= K) {
        int64_t M1 = M / 2;
        int64_t M2 = M - M1;
        morton_gemm_recursive(A, B, C, lda, ldb, ldc, M1, N, K, threshold);
        morton_gemm_recursive(A + M1 * lda, B, C + M1 * ldc, lda, ldb, ldc, M2, N, K, threshold);
    } else if (N >= M && N >= K) {
        int64_t N1 = N / 2;
        int64_t N2 = N - N1;
        morton_gemm_recursive(A, B, C, lda, ldb, ldc, M, N1, K, threshold);
        morton_gemm_recursive(A, B + N1, C + N1, lda, ldb, ldc, M, N2, K, threshold);
    } else {
        int64_t K1 = K / 2;
        int64_t K2 = K - K1;
        morton_gemm_recursive(A, B, C, lda, ldb, ldc, M, N, K1, threshold);
        morton_gemm_recursive(A + K1, B + K1 * ldb, C, lda, ldb, ldc, M, N, K2, threshold);
    }
}
} // namespace

std::shared_ptr<NDArray> morton_gemm(const NDArray& a, const NDArray& b, int64_t leaf_threshold) {
    if (a.ndim() != 2 || b.ndim() != 2) throw std::invalid_argument("morton_gemm: 2D matrices required");
    int64_t M = a.shape()[0];
    int64_t K = a.shape()[1];
    int64_t K_b = b.shape()[0];
    int64_t N = b.shape()[1];
    if (K != K_b) throw std::invalid_argument("morton_gemm: inner dimension mismatch");

    auto a_c = a.astype(DataType::Float32, false)->ascontiguousarray();
    auto b_c = b.astype(DataType::Float32, false)->ascontiguousarray();
    auto out = NDArray::zeros({M, N}, DataType::Float32, a.device());

    morton_gemm_recursive(
        a_c->data<float>(), b_c->data<float>(), out->data<float>(),
        K, N, N, M, N, K, leaf_threshold);
    return out;
}

// Quantized GEMM (Q-GEMM) Engine
std::shared_ptr<NDArray> q_gemm(
    const NDArray& a, const NDArray& b,
    float scale_a, float scale_b,
    const std::shared_ptr<NDArray>& bias) {
    if (a.ndim() != 2 || b.ndim() != 2) throw std::invalid_argument("q_gemm: 2D matrices required");
    int64_t M = a.shape()[0];
    int64_t K = a.shape()[1];
    int64_t K_b = b.shape()[0];
    int64_t N = b.shape()[1];
    if (K != K_b) throw std::invalid_argument("q_gemm: inner dimensions mismatch");

    auto a_c = a.is_c_contiguous() ? std::const_pointer_cast<NDArray>(a.shared_from_this()) : a.ascontiguousarray();
    auto b_c = b.is_c_contiguous() ? std::const_pointer_cast<NDArray>(b.shared_from_this()) : b.ascontiguousarray();

    auto out = NDArray::zeros({M, N}, DataType::Float32, a.device());
    float* out_p = out->data<float>();
    float total_scale = scale_a * scale_b;

    const float* bias_p = nullptr;
    std::shared_ptr<NDArray> bias_c = nullptr;
    if (bias) {
        bias_c = bias->astype(DataType::Float32, false)->ascontiguousarray();
        bias_p = bias_c->data<float>();
    }

    if (a.dtype() == DataType::Int8 && b.dtype() == DataType::Int8) {
        const int8_t* ap = a_c->data<int8_t>();
        const int8_t* bp = b_c->data<int8_t>();
        for (int64_t i = 0; i < M; ++i) {
            for (int64_t j = 0; j < N; ++j) {
                int32_t acc = 0;
                #pragma clang loop vectorize(enable)
                for (int64_t k = 0; k < K; ++k) {
                    acc += static_cast<int32_t>(ap[i * K + k]) * static_cast<int32_t>(bp[k * N + j]);
                }
                float val = static_cast<float>(acc) * total_scale;
                if (bias_p) {
                    val += (bias->size() == static_cast<size_t>(N)) ? bias_p[j] : bias_p[i * N + j];
                }
                out_p[i * N + j] = val;
            }
        }
    } else {
        auto a_f = a.astype(DataType::Float32, false);
        auto b_f = b.astype(DataType::Float32, false);
        auto res = matmul(*a_f, *b_f);
        if (total_scale != 1.0f) {
            res = res->multiply_scalar(static_cast<double>(total_scale));
        }
        if (bias_p) {
            res = res->add(*bias_c);
        }
        return res;
    }
    return out;
}

// Asynchronous Double-Buffered GEMM
std::shared_ptr<NDArray> async_double_buffered_gemm(const NDArray& a, const NDArray& b, size_t num_buffers) {
    if (a.ndim() != 2 || b.ndim() != 2) throw std::invalid_argument("async_double_buffered_gemm: 2D matrices required");
    int64_t M = a.shape()[0];
    int64_t K = a.shape()[1];
    int64_t K_b = b.shape()[0];
    int64_t N = b.shape()[1];
    if (K != K_b) throw std::invalid_argument("async_double_buffered_gemm: inner dimensions mismatch");

    if (num_buffers < 2) num_buffers = 2;
    int64_t chunk_m = (M + num_buffers - 1) / num_buffers;

    auto out = NDArray::zeros({M, N}, DataType::Float32, a.device());
    std::vector<std::thread> workers;

    for (size_t buf = 0; buf < num_buffers; ++buf) {
        int64_t start_m = buf * chunk_m;
        if (start_m >= M) break;
        int64_t end_m = std::min(M, start_m + chunk_m);

        workers.emplace_back([&a, &b, out, start_m, end_m, N]() {
            auto a_slice = a.slice({Slice(start_m, end_m, 1), Slice(0, a.shape()[1], 1)});
            auto c_chunk = matmul(*a_slice, b);
            auto c_chunk_c = c_chunk->astype(DataType::Float32, false)->ascontiguousarray();

            float* out_ptr = out->data<float>() + start_m * N;
            const float* chunk_ptr = c_chunk_c->data<float>();
            std::memcpy(out_ptr, chunk_ptr, (end_m - start_m) * N * sizeof(float));
        });
    }

    for (auto& w : workers) {
        if (w.joinable()) w.join();
    }
    return out;
}

// Batched Randomized SVD & Fast PCA
std::tuple<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> randomized_svd(
    const NDArray& a, int64_t k, int64_t n_iter, uint64_t seed) {
    if (a.ndim() != 2) throw std::invalid_argument("randomized_svd: 2D matrix required");
    int64_t M = a.shape()[0];
    int64_t N = a.shape()[1];
    if (k <= 0) throw std::invalid_argument("randomized_svd: k must be > 0");

    int64_t max_rank = std::min(M, N);
    if (k > max_rank) k = max_rank;
    int64_t p = std::min(static_cast<int64_t>(10), max_rank - k);
    int64_t l = k + p;

    auto omega = NDArray::create({N, l}, DataType::Float64, a.device(), false);
    double* om_p = omega->data<double>();
    uint64_t state = (seed == 0) ? 123456789ULL : seed;
    auto lcg_rand = [&state]() -> double {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(state >> 11) * (1.0 / 9007199254740992.0);
    };

    for (int64_t i = 0; i < N * l; i += 2) {
        double u1 = std::max(1e-15, lcg_rand());
        double u2 = lcg_rand();
        double r = std::sqrt(-2.0 * std::log(u1));
        double theta = 2.0 * M_PI * u2;
        om_p[i] = r * std::cos(theta);
        if (i + 1 < N * l) om_p[i + 1] = r * std::sin(theta);
    }

    auto a_f64 = a.astype(DataType::Float64, false)->ascontiguousarray();
    auto a_t = a_f64->transpose();

    auto Y = matmul(*a_f64, *omega);

    for (int64_t it = 0; it < n_iter; ++it) {
        auto Z = matmul(*a_t, *Y);
        Y = matmul(*a_f64, *Z);
    }

    auto [Q, R_qr] = qr(*Y, "reduced");
    auto Q_t = Q->transpose();
    auto B = matmul(*Q_t, *a_f64);

    auto [U_B, S_full, Vh_full] = svd(*B, false, true);
    auto U_full = matmul(*Q, *U_B);

    auto U_k = NDArray::create({M, k}, DataType::Float64, a.device(), false);
    auto S_k = NDArray::create({k}, DataType::Float64, a.device(), false);
    auto Vh_k = NDArray::create({k, N}, DataType::Float64, a.device(), false);

    const double* u_in = U_full->data<double>();
    double* u_out = U_k->data<double>();
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t c = 0; c < k; ++c) {
            u_out[r * k + c] = u_in[r * l + c];
        }
    }

    std::memcpy(S_k->data<double>(), S_full->data<double>(), k * sizeof(double));

    const double* vh_in = Vh_full->data<double>();
    double* vh_out = Vh_k->data<double>();
    std::memcpy(vh_out, vh_in, k * N * sizeof(double));

    return {U_k, S_k, Vh_k};
}

std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> fast_pca(
    const NDArray& a, int64_t n_components, int64_t n_iter, uint64_t seed) {
    if (a.ndim() != 2) throw std::invalid_argument("fast_pca: 2D matrix required");
    int64_t M = a.shape()[0];

    auto a_f64 = a.astype(DataType::Float64, false)->ascontiguousarray();
    auto mean_row = a_f64->mean({0}, true);
    auto centered = a_f64->subtract(*mean_row);

    auto [U, S, Vh] = randomized_svd(*centered, n_components, n_iter, seed);

    auto exp_var = NDArray::create({n_components}, DataType::Float64, a.device(), false);
    const double* s_ptr = S->data<double>();
    double* ev_ptr = exp_var->data<double>();
    double denom = std::max(1.0, static_cast<double>(M - 1));
    for (int64_t i = 0; i < n_components; ++i) {
        ev_ptr[i] = (s_ptr[i] * s_ptr[i]) / denom;
    }

    return {Vh, exp_var};
}

// High-Performance Image-to-Col (im2col) & col2im
std::shared_ptr<NDArray> im2col(
    const NDArray& x, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w) {
    if (x.ndim() != 4 && x.ndim() != 3) {
        throw std::invalid_argument("im2col: expected 4D (N, C, H, W) or 3D (C, H, W) tensor");
    }

    int64_t N = (x.ndim() == 4) ? x.shape()[0] : 1;
    int64_t C = (x.ndim() == 4) ? x.shape()[1] : x.shape()[0];
    int64_t H = (x.ndim() == 4) ? x.shape()[2] : x.shape()[1];
    int64_t W = (x.ndim() == 4) ? x.shape()[3] : x.shape()[2];

    int64_t out_h = (H + 2 * pad_h - kernel_h) / stride_h + 1;
    int64_t out_w = (W + 2 * pad_w - kernel_w) / stride_w + 1;

    if (out_h <= 0 || out_w <= 0) {
        throw std::invalid_argument("im2col: invalid kernel, stride or padding causing non-positive output dimensions");
    }

    int64_t rows = N * out_h * out_w;
    int64_t cols = C * kernel_h * kernel_w;

    auto x_c = x.astype(DataType::Float32, false)->ascontiguousarray();
    const float* in_ptr = x_c->data<float>();

    auto result = NDArray::create({rows, cols}, DataType::Float32, x.device(), false);
    float* out_ptr = result->data<float>();

    for (int64_t n = 0; n < N; ++n) {
        for (int64_t oh = 0; oh < out_h; ++oh) {
            for (int64_t ow = 0; ow < out_w; ++ow) {
                int64_t row_idx = (n * out_h + oh) * out_w + ow;
                int64_t col_idx = 0;

                for (int64_t c = 0; c < C; ++c) {
                    for (int64_t kh = 0; kh < kernel_h; ++kh) {
                        int64_t ih = oh * stride_h - pad_h + kh;
                        for (int64_t kw = 0; kw < kernel_w; ++kw) {
                            int64_t iw = ow * stride_w - pad_w + kw;
                            float val = 0.0f;
                            if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                                int64_t in_offset = ((n * C + c) * H + ih) * W + iw;
                                val = in_ptr[in_offset];
                            }
                            out_ptr[row_idx * cols + col_idx] = val;
                            col_idx++;
                        }
                    }
                }
            }
        }
    }
    return result;
}

std::shared_ptr<NDArray> col2im(
    const NDArray& cols, const std::vector<int64_t>& output_shape,
    int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h, int64_t stride_w,
    int64_t pad_h, int64_t pad_w) {
    if (output_shape.size() != 4 && output_shape.size() != 3) {
        throw std::invalid_argument("col2im: output_shape must be 3D or 4D");
    }
    int64_t N = (output_shape.size() == 4) ? output_shape[0] : 1;
    int64_t C = (output_shape.size() == 4) ? output_shape[1] : output_shape[0];
    int64_t H = (output_shape.size() == 4) ? output_shape[2] : output_shape[1];
    int64_t W = (output_shape.size() == 4) ? output_shape[3] : output_shape[2];

    int64_t out_h = (H + 2 * pad_h - kernel_h) / stride_h + 1;
    int64_t out_w = (W + 2 * pad_w - kernel_w) / stride_w + 1;
    int64_t num_cols = C * kernel_h * kernel_w;

    auto cols_c = cols.astype(DataType::Float32, false)->ascontiguousarray();
    const float* cols_ptr = cols_c->data<float>();

    auto result = NDArray::zeros(output_shape, DataType::Float32, cols.device());
    float* im_ptr = result->data<float>();

    for (int64_t n = 0; n < N; ++n) {
        for (int64_t oh = 0; oh < out_h; ++oh) {
            for (int64_t ow = 0; ow < out_w; ++ow) {
                int64_t row_idx = (n * out_h + oh) * out_w + ow;
                int64_t col_idx = 0;

                for (int64_t c = 0; c < C; ++c) {
                    for (int64_t kh = 0; kh < kernel_h; ++kh) {
                        int64_t ih = oh * stride_h - pad_h + kh;
                        for (int64_t kw = 0; kw < kernel_w; ++kw) {
                            int64_t iw = ow * stride_w - pad_w + kw;
                            if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                                int64_t in_offset = ((n * C + c) * H + ih) * W + iw;
                                im_ptr[in_offset] += cols_ptr[row_idx * num_cols + col_idx];
                            }
                            col_idx++;
                        }
                    }
                }
            }
        }
    }
    return result;
}

// Arbitrary Rank Tensor Contraction Engine (tensordot)
std::shared_ptr<NDArray> tensordot(
    const NDArray& a, const NDArray& b,
    const std::vector<int64_t>& axes_a_in, const std::vector<int64_t>& axes_b_in) {
    if (axes_a_in.size() != axes_b_in.size()) {
        throw std::invalid_argument("tensordot: axes_a and axes_b must have the same length");
    }

    int64_t ndim_a = a.ndim();
    int64_t ndim_b = b.ndim();

    std::vector<int64_t> axes_a = axes_a_in;
    for (auto& ax : axes_a) {
        if (ax < 0) ax += ndim_a;
        if (ax < 0 || ax >= ndim_a) throw std::invalid_argument("tensordot: axis out of range for a");
    }

    std::vector<int64_t> axes_b = axes_b_in;
    for (auto& ax : axes_b) {
        if (ax < 0) ax += ndim_b;
        if (ax < 0 || ax >= ndim_b) throw std::invalid_argument("tensordot: axis out of range for b");
    }

    int64_t k_dim = 1;
    for (size_t i = 0; i < axes_a.size(); ++i) {
        if (a.shape()[axes_a[i]] != b.shape()[axes_b[i]]) {
            throw std::invalid_argument("tensordot: contracted dimensions do not match at position " + std::to_string(i));
        }
        k_dim *= a.shape()[axes_a[i]];
    }

    std::vector<int64_t> free_a;
    std::vector<int64_t> res_shape_a;
    int64_t m_dim = 1;
    for (int64_t i = 0; i < ndim_a; ++i) {
        if (std::find(axes_a.begin(), axes_a.end(), i) == axes_a.end()) {
            free_a.push_back(i);
            res_shape_a.push_back(a.shape()[i]);
            m_dim *= a.shape()[i];
        }
    }

    std::vector<int64_t> free_b;
    std::vector<int64_t> res_shape_b;
    int64_t n_dim = 1;
    for (int64_t i = 0; i < ndim_b; ++i) {
        if (std::find(axes_b.begin(), axes_b.end(), i) == axes_b.end()) {
            free_b.push_back(i);
            res_shape_b.push_back(b.shape()[i]);
            n_dim *= b.shape()[i];
        }
    }

    std::vector<int64_t> perm_a = free_a;
    perm_a.insert(perm_a.end(), axes_a.begin(), axes_a.end());

    std::vector<int64_t> perm_b = axes_b;
    perm_b.insert(perm_b.end(), free_b.begin(), free_b.end());

    auto a_perm = a.transpose(perm_a)->ascontiguousarray();
    auto b_perm = b.transpose(perm_b)->ascontiguousarray();

    auto a_2d = a_perm->reshape({m_dim, k_dim});
    auto b_2d = b_perm->reshape({k_dim, n_dim});

    auto c_2d = matmul(*a_2d, *b_2d);

    std::vector<int64_t> final_shape = res_shape_a;
    final_shape.insert(final_shape.end(), res_shape_b.begin(), res_shape_b.end());
    if (final_shape.empty()) {
        final_shape = {1};
    }

    return c_2d->reshape(final_shape);
}

std::shared_ptr<NDArray> tensordot(const NDArray& a, const NDArray& b, int64_t axes) {
    if (axes < 0) throw std::invalid_argument("tensordot: axes must be >= 0");
    std::vector<int64_t> axes_a(axes);
    std::vector<int64_t> axes_b(axes);
    for (int64_t i = 0; i < axes; ++i) {
        axes_a[i] = a.ndim() - axes + i;
        axes_b[i] = i;
    }
    return tensordot(a, b, axes_a, axes_b);
}

// Fused Activation GEMMs (matmul_act)
std::shared_ptr<NDArray> matmul_act(
    const NDArray& a, const NDArray& b,
    const std::shared_ptr<NDArray>& bias,
    const std::string& activation,
    float alpha) {
    auto c = matmul(a, b);

    if (bias) {
        c = c->add(*bias);
    }

    if (activation.empty() || activation == "identity" || activation == "linear" || activation == "none") {
        return c;
    }

    auto c_c = c->astype(DataType::Float32, false)->ascontiguousarray();
    float* p = c_c->data<float>();
    size_t total = c_c->size();

    if (activation == "relu") {
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < total; ++i) {
            p[i] = std::max(0.0f, p[i]);
        }
    } else if (activation == "gelu") {
        constexpr float sqrt_2_over_pi = 0.7978845608028654f;
        for (size_t i = 0; i < total; ++i) {
            float x = p[i];
            float cube = x * x * x;
            float inner = sqrt_2_over_pi * (x + 0.044715f * cube);
            p[i] = 0.5f * x * (1.0f + std::tanh(inner));
        }
    } else if (activation == "silu" || activation == "swish") {
        for (size_t i = 0; i < total; ++i) {
            float x = p[i];
            float sig = 1.0f / (1.0f + std::exp(-x));
            p[i] = x * sig;
        }
    } else if (activation == "sigmoid") {
        for (size_t i = 0; i < total; ++i) {
            p[i] = 1.0f / (1.0f + std::exp(-p[i]));
        }
    } else if (activation == "tanh") {
        for (size_t i = 0; i < total; ++i) {
            p[i] = std::tanh(p[i]);
        }
    } else if (activation == "leaky_relu") {
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < total; ++i) {
            p[i] = p[i] > 0.0f ? p[i] : (alpha * p[i]);
        }
    } else {
        throw std::invalid_argument("matmul_act: unknown activation function '" + activation + "'");
    }

    return c_c;
}

} // namespace linalg

// NDArray methods
std::shared_ptr<NDArray> NDArray::matmul(const NDArray& other) const {
    DataType result_type = dtype() == DataType::Float32 && other.dtype() == DataType::Float32 ? DataType::Float32 : DataType::Float64;
    std::optional<ScopedOperationProfile> profile;
    if (DeviceProfiler::instance().is_active()) {
        profile.emplace("matmul", result_type, DeviceType::CPU, shape());
        profile->event.requested_device = DeviceContextManager::get_thread_device();
    }
    if (ndim() == 2 && other.ndim() == 2 && dtype() == DataType::Float32 && other.dtype() == DataType::Float32 &&
        is_c_contiguous() && other.is_c_contiguous() &&
        DeviceContextManager::get_thread_device() != DeviceType::HeterogeneousSplit) {
        if (shape()[1] != other.shape()[0]) throw std::invalid_argument("matmul: incompatible inner dimensions");
        auto checked = [](size_t a, size_t b) {
            if (b && a > SIZE_MAX / b) throw std::overflow_error("matmul size overflow");
            return a * b;
        };
        size_t M = shape()[0], K = shape()[1], N = other.shape()[1];
        DeviceType dev = DeviceCoExecutionManager::promote_device(device(), other.device());
        if (DeviceContextManager::get_thread_device() == DeviceType::Auto) {
            DispatchRequest request;
            request.gpu = DeviceDispatcher::instance().primary_gpu_device();
            request.operands = {{device(), nbytes(), device() == DeviceType::Metal},
                                {other.device(), other.nbytes(), other.device() == DeviceType::Metal}};
            request.flops = checked(2, checked(M, checked(K, N)));
            request.output_bytes = checked(checked(M, N), sizeof(float));
            auto decision = DeviceDispatcher::choose(request, DeviceDispatcher::instance().cost_model(request.gpu));
            dev = decision.device;
            if (profile) {
                profile->event.dispatch_reason = decision.reason;
                profile->event.estimated_transfer_bytes = decision.transfer_bytes;
            }
        }
        if (DeviceContextManager::strict_device()) dev = DeviceContextManager::get_thread_device();
        auto operands = DeviceCoExecutionManager::instance().prepare_operands(*this, other, dev);
        auto left = operands.first, right = operands.second;
        if (dev == DeviceType::CPU) {
            DeviceContextManager::require_execution_device(DeviceType::CPU, "matmul");
            return linalg::matmul(*left, *right);
        }
        auto out = NDArray::create({static_cast<int64_t>(M), static_cast<int64_t>(N)}, DataType::Float32, dev, false);
#ifdef OPENKL_ENABLE_METAL
        if (dev == DeviceType::Metal && metal::is_available()) {
            if (profile && K) profile->event.device = DeviceType::Metal;
            metal::matmul_float(left->raw_data(), right->raw_data(), out->raw_data(), M, K, N,
                left->offset_bytes() ? nullptr : left->buffer()->native_handle(),
                right->offset_bytes() ? nullptr : right->buffer()->native_handle(), out->buffer()->native_handle());
            return out;
        }
#endif
#ifdef OPENKL_ENABLE_CUDA
        if (dev == DeviceType::CUDA && cuda::is_available()) {
            if (profile) profile->event.device = DeviceType::CUDA;
            cuda::matmul_float(left->raw_data(), right->raw_data(), out->raw_data(), M, K, N);
            return out;
        }
#endif
#ifdef OPENKL_ENABLE_HIP
        if (dev == DeviceType::HIP && hip::is_available()) {
            if (profile) profile->event.device = DeviceType::HIP;
            hip::matmul_float(left->raw_data(), right->raw_data(), out->raw_data(), M, K, N);
            return out;
        }
#endif
    }
    if (profile && (device() != DeviceType::CPU || other.device() != DeviceType::CPU))
        profile->event.fallback_reason = "CPU fallback for matrix dtype, rank, or layout";
    DeviceContextManager::require_execution_device(DeviceType::CPU, "matmul");
    return linalg::matmul(*this, other);
}

std::shared_ptr<NDArray> NDArray::dot(const NDArray& other) const {
    return linalg::dot(*this, other);
}

std::shared_ptr<NDArray> NDArray::trace(int64_t offset, int64_t axis1, int64_t axis2) const {
    (void)axis1; (void)axis2;
    if (ndim() < 2) throw std::invalid_argument("trace: array must have dimension >= 2");
    int64_t n = std::min(shape_[0], shape_[1]);
    auto contig = is_c_contiguous() ? std::const_pointer_cast<NDArray>(shared_from_this()) : ascontiguousarray();

    double total = 0.0;
    if (dtype_ == DataType::Float64) {
        const double* p = contig->data<double>();
        for (int64_t i = 0; i < n; ++i) {
            int64_t r = i;
            int64_t c = i + offset;
            if (r >= 0 && r < shape_[0] && c >= 0 && c < shape_[1]) {
                total += p[r * shape_[1] + c];
            }
        }
    } else {
        auto f64 = contig->astype(DataType::Float64, false);
        return f64->trace(offset, axis1, axis2)->astype(dtype_, false);
    }
    auto out = create({1}, dtype_, device(), false);
    out->data<double>()[0] = total;
    return out;
}

std::shared_ptr<NDArray> NDArray::fma_gemm(const NDArray& other) const {
    return linalg::fma_gemm(*this, other);
}

std::shared_ptr<NDArray> NDArray::morton_gemm(const NDArray& other, int64_t leaf_threshold) const {
    return linalg::morton_gemm(*this, other, leaf_threshold);
}

std::shared_ptr<NDArray> NDArray::tensordot(const NDArray& other, const std::vector<int64_t>& axes_a, const std::vector<int64_t>& axes_b) const {
    return linalg::tensordot(*this, other, axes_a, axes_b);
}

std::shared_ptr<NDArray> NDArray::tensordot(const NDArray& other, int64_t axes) const {
    return linalg::tensordot(*this, other, axes);
}

std::shared_ptr<NDArray> NDArray::matmul_act(const NDArray& other, const std::shared_ptr<NDArray>& bias, const std::string& activation, float alpha) const {
    return linalg::matmul_act(*this, other, bias, activation, alpha);
}

} // namespace openkl
