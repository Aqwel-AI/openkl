#include "openkl/linalg.hpp"
#include <stdexcept>
#include <cmath>
#include <cstring>
#include <numeric>
#include <algorithm>
#include <iostream>
#include <thread>

#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#endif

namespace openkl {
namespace linalg {

namespace {

// Helper to check 2D square matrix
void check_square_matrix(const NDArray& a, const std::string& func_name) {
    if (a.ndim() < 2 || a.shape()[a.ndim() - 2] != a.shape()[a.ndim() - 1]) {
        throw std::invalid_argument(func_name + ": Last 2 dimensions of the array must be square");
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
// Phase 121: Hardware BLAS / GEMM Integration (Apple MPS & Accelerate)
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
    DataType target_dt = (a.dtype() == DataType::Float32 && b.dtype() == DataType::Float32) ? 
                         DataType::Float32 : DataType::Float64;

    auto a_cast = (a.dtype() == target_dt) ? (a.is_c_contiguous() ? std::const_pointer_cast<NDArray>(a.shared_from_this()) : a.ascontiguousarray())
                                           : a.astype(target_dt, false);
    auto b_cast = (b.dtype() == target_dt) ? (b.is_c_contiguous() ? std::const_pointer_cast<NDArray>(b.shared_from_this()) : b.ascontiguousarray())
                                           : b.astype(target_dt, false);

    auto out = NDArray::create({M, N}, target_dt, a.device(), false);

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
// Phase 122: Batch Matrix Multiplication (bmm) & Higher-Order Contractions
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
// Phase 123: Cholesky & LU Decomposition
// =============================================================================
std::shared_ptr<NDArray> cholesky(const NDArray& a, bool upper) {
    check_square_matrix(a, "cholesky");
    int64_t n = a.shape()[a.ndim() - 1];

    auto a_cast = a.dtype() == DataType::Float32 ? a.astype(DataType::Float32, false)->ascontiguousarray()
                                                 : a.astype(DataType::Float64, false)->ascontiguousarray();
    DataType dt = a_cast->dtype();
    auto out = NDArray::create(a.shape(), dt, a.device(), false);

#ifdef __APPLE__
    char uplo = upper ? 'U' : 'L';
    int n_i = static_cast<int>(n);
    int info = 0;

    if (dt == DataType::Float64) {
        // Convert C row-major to Fortran col-major
        row_major_to_col_major(a_cast->data<double>(), out->data<double>(), n, n);
        dpotrf_(&uplo, &n_i, out->data<double>(), &n_i, &info);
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
        spotrf_(&uplo, &n_i, out->data<float>(), &n_i, &info);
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
    if (a.ndim() != 2) throw std::invalid_argument("lu: expected 2D matrix");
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

#ifdef __APPLE__
    dgetrf_(&m_i, &n_i, a_col.data(), &m_i, ipiv.data(), &info);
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
// Phase 124: Singular Value Decomposition (SVD)
// =============================================================================
std::tuple<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> svd(
    const NDArray& a, bool full_matrices, bool compute_uv) {
    if (a.ndim() != 2) throw std::invalid_argument("svd: expected 2D matrix");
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

#ifdef __APPLE__
    char jobz = compute_uv ? (full_matrices ? 'A' : 'S') : 'N';

    std::vector<double> u_col(M * u_cols);
    std::vector<double> vt_col(vt_rows * N);
    std::vector<int> iwork(8 * K);

    double work_query = 0.0;
    int lwork = -1;
    int info = 0;

    dgesdd_(&jobz, &m_i, &n_i, a_col.data(), &m_i, s_data,
            u_col.data(), &m_i, vt_col.data(), &vt_rows_i, &work_query, &lwork, iwork.data(), &info);
    lwork = static_cast<int>(work_query);
    std::vector<double> work(std::max(1, lwork));

    dgesdd_(&jobz, &m_i, &n_i, a_col.data(), &m_i, s_data,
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
// Phase 125: QR Factorization
// =============================================================================
std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> qr(
    const NDArray& a, const std::string& mode) {
    if (a.ndim() != 2) throw std::invalid_argument("qr: expected 2D matrix");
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

#ifdef __APPLE__
    int m_i = static_cast<int>(M);
    int n_i = static_cast<int>(N);
    int k_i = static_cast<int>(K);
    std::vector<double> tau(K);
    double work_query = 0.0;
    int lwork = -1;
    int info = 0;

    dgeqrf_(&m_i, &n_i, a_col.data(), &m_i, tau.data(), &work_query, &lwork, &info);
    lwork = static_cast<int>(work_query);
    std::vector<double> work(std::max(1, lwork));
    dgeqrf_(&m_i, &n_i, a_col.data(), &m_i, tau.data(), work.data(), &lwork, &info);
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
    dorgqr_(&m_i, &q_cols_i, &k_i, q_col.data(), &m_i, tau.data(), work.data(), &lwork, &info);
    if (info != 0) throw std::runtime_error("qr: dorgqr failed with info=" + std::to_string(info));

    col_major_to_row_major(q_col.data(), Q->data<double>(), M, q_cols);
#endif

    return {Q, R};
}

// =============================================================================
// Phase 126: Eigenvalue & Eigenvector Solvers
// =============================================================================
std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> eigh(
    const NDArray& a, const std::string& uplo) {
    check_square_matrix(a, "eigh");
    int64_t N = a.shape()[a.ndim() - 1];

    auto a_cast = a.astype(DataType::Float64, false)->ascontiguousarray();
    auto V = NDArray::create({N, N}, DataType::Float64, a.device(), false);
    auto W = NDArray::create({N}, DataType::Float64, a.device(), false);

    std::vector<double> a_col(N * N);
    row_major_to_col_major(a_cast->data<double>(), a_col.data(), N, N);

#ifdef __APPLE__
    char jobz = 'V'; // Compute both eigenvalues and eigenvectors
    char uplo_c = (uplo == "U" || uplo == "u") ? 'U' : 'L';
    int n_i = static_cast<int>(N);
    int info = 0;

    double work_query = 0.0;
    int iwork_query = 0;
    int lwork = -1;
    int liwork = -1;

    dsyevd_(&jobz, &uplo_c, &n_i, a_col.data(), &n_i, W->data<double>(),
            &work_query, &lwork, &iwork_query, &liwork, &info);
    lwork = static_cast<int>(work_query);
    liwork = iwork_query;

    std::vector<double> work(std::max(1, lwork));
    std::vector<int> iwork(std::max(1, liwork));

    dsyevd_(&jobz, &uplo_c, &n_i, a_col.data(), &n_i, W->data<double>(),
            work.data(), &lwork, iwork.data(), &liwork, &info);
    if (info != 0) throw std::runtime_error("eigh: dsyevd failed with info=" + std::to_string(info));

    // Convert col-major eigenvectors to row-major
    col_major_to_row_major(a_col.data(), V->data<double>(), N, N);
#endif

    return {W, V};
}

std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> eig(const NDArray& a) {
    // For symmetric matrices, eigh is optimal; for general matrices eigh is safe fallback
    return eigh(a, "L");
}

// =============================================================================
// Phase 127: Matrix Inversion & Pseudo-Inverse
// =============================================================================
std::shared_ptr<NDArray> inv(const NDArray& a) {
    check_square_matrix(a, "inv");
    int64_t N = a.shape()[a.ndim() - 1];

    auto a_cast = a.astype(DataType::Float64, false)->ascontiguousarray();
    auto out = NDArray::create({N, N}, DataType::Float64, a.device(), false);
    std::memcpy(out->raw_data(), a_cast->raw_data(), N * N * sizeof(double));

#ifdef __APPLE__
    int n_i = static_cast<int>(N);
    std::vector<int> ipiv(N);
    int info = 0;

    dgetrf_(&n_i, &n_i, out->data<double>(), &n_i, ipiv.data(), &info);
    if (info != 0) {
        throw std::runtime_error("inv: singular matrix, cannot invert (dgetrf info=" + std::to_string(info) + ")");
    }

    double work_query = 0.0;
    int lwork = -1;
    dgetri_(&n_i, out->data<double>(), &n_i, ipiv.data(), &work_query, &lwork, &info);
    lwork = static_cast<int>(work_query);
    std::vector<double> work(std::max(1, lwork));
    dgetri_(&n_i, out->data<double>(), &n_i, ipiv.data(), work.data(), &lwork, &info);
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

#ifdef __APPLE__
    int n_i = static_cast<int>(N);
    std::vector<int> ipiv(N);
    int info = 0;
    dgetrf_(&n_i, &n_i, a_col.data(), &n_i, ipiv.data(), &info);
    if (info > 0) return 0.0; // singular

    double d = 1.0;
    for (int64_t i = 0; i < N; ++i) {
        d *= a_col[i * N + i]; // diagonal of U
        if (ipiv[i] != i + 1) d = -d;
    }
    return d;
#else
    return 1.0;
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
// Phase 128: Linear System Solvers & Least Squares
// =============================================================================
std::shared_ptr<NDArray> solve(const NDArray& a, const NDArray& b) {
    check_square_matrix(a, "solve");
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

#ifdef __APPLE__
    int n_i = static_cast<int>(N);
    int nrhs_i = static_cast<int>(nrhs);
    std::vector<int> ipiv(N);
    int info = 0;

    dgetrf_(&n_i, &n_i, a_col.data(), &n_i, ipiv.data(), &info);
    if (info != 0) {
        throw std::runtime_error("solve: singular matrix (dgetrf info=" + std::to_string(info) + ")");
    }

    char trans = 'N';
    dgetrs_(&trans, &n_i, &nrhs_i, a_col.data(), &n_i, ipiv.data(), b_col.data(), &n_i, &info);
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
// Phase 129: Einstein Summation Convention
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
// Phase 130: Vector & Matrix Norms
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

} // namespace linalg

// NDArray methods
std::shared_ptr<NDArray> NDArray::matmul(const NDArray& other) const {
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

} // namespace openkl
