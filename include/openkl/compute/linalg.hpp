#pragma once

#include "openkl/ndarray.hpp"
#include <vector>
#include <string>
#include <tuple>
#include <memory>

namespace openkl {
namespace linalg {

// Hardware BLAS / GEMM Integration (Apple MPS & Accelerate & cuBLAS)
std::shared_ptr<NDArray> matmul(const NDArray& a, const NDArray& b);
std::shared_ptr<NDArray> dot(const NDArray& a, const NDArray& b);

// Batch Matrix Multiplication & Higher-Order Contractions
std::shared_ptr<NDArray> bmm(const NDArray& a, const NDArray& b);

// Cholesky & LU Decomposition
std::shared_ptr<NDArray> cholesky(const NDArray& a, bool upper = false);
std::tuple<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> lu(const NDArray& a);

// Singular Value Decomposition (SVD)
std::tuple<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> svd(
    const NDArray& a, bool full_matrices = true, bool compute_uv = true);

// QR Factorization
std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> qr(
    const NDArray& a, const std::string& mode = "reduced");

// Eigenvalue & Eigenvector Solvers
std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> eigh(
    const NDArray& a, const std::string& uplo = "L");
std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> eig(
    const NDArray& a);

// Matrix Inversion, Pseudo-Inverse & Invariants
std::shared_ptr<NDArray> inv(const NDArray& a);
std::shared_ptr<NDArray> pinv(const NDArray& a, double rcond = 1e-15);
double det(const NDArray& a);
int64_t matrix_rank(const NDArray& a, double tol = -1.0);
double cond(const NDArray& a, const std::string& p = "2");

// Linear System Solvers & Least Squares
std::shared_ptr<NDArray> solve(const NDArray& a, const NDArray& b);
std::tuple<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>, int64_t, std::shared_ptr<NDArray>> lstsq(
    const NDArray& a, const NDArray& b, double rcond = -1.0);

// Einstein Summation Convention
std::shared_ptr<NDArray> einsum(const std::string& subscripts, const std::vector<std::shared_ptr<NDArray>>& operands);

// Vector & Matrix Norms
std::shared_ptr<NDArray> norm(
    const NDArray& a, const std::string& ord = "fro", const std::vector<int64_t>& axis = {}, bool keepdims = false);

// =============================================================================
// Hardware Tensor Core & Matrix Co-Processing
// =============================================================================

// Apple AMX Coprocessor & Accelerate Kernels
bool amx_is_available();
std::shared_ptr<NDArray> amx_matmul(const NDArray& a, const NDArray& b);

// NVIDIA CUDA WMMA Tensor Core Kernels
bool wmma_is_available();
std::shared_ptr<NDArray> wmma_gemm(const NDArray& a, const NDArray& b);

// Fused Multiply-Add (FMA) Register Tiled GEMM
std::shared_ptr<NDArray> fma_gemm(const NDArray& a, const NDArray& b);

// Cache-Oblivious Morton (Z-Order) Tiled GEMM
std::shared_ptr<NDArray> morton_gemm(const NDArray& a, const NDArray& b, int64_t leaf_threshold = 64);

// Quantized GEMM (Q-GEMM) Engine
std::shared_ptr<NDArray> q_gemm(
    const NDArray& a, const NDArray& b,
    float scale_a = 1.0f, float scale_b = 1.0f,
    const std::shared_ptr<NDArray>& bias = nullptr);

// Asynchronous Double-Buffered GEMM
std::shared_ptr<NDArray> async_double_buffered_gemm(const NDArray& a, const NDArray& b, size_t num_buffers = 2);

// Batched Randomized SVD & Fast PCA
std::tuple<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> randomized_svd(
    const NDArray& a, int64_t k, int64_t n_iter = 2, uint64_t seed = 42);
std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> fast_pca(
    const NDArray& a, int64_t n_components, int64_t n_iter = 2, uint64_t seed = 42);

// High-Performance Image-to-Col (im2col) & col2im
std::shared_ptr<NDArray> im2col(
    const NDArray& x, int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h = 1, int64_t stride_w = 1,
    int64_t pad_h = 0, int64_t pad_w = 0);
std::shared_ptr<NDArray> col2im(
    const NDArray& cols, const std::vector<int64_t>& output_shape,
    int64_t kernel_h, int64_t kernel_w,
    int64_t stride_h = 1, int64_t stride_w = 1,
    int64_t pad_h = 0, int64_t pad_w = 0);

// Arbitrary Rank Tensor Contraction Engine (tensordot)
std::shared_ptr<NDArray> tensordot(
    const NDArray& a, const NDArray& b,
    const std::vector<int64_t>& axes_a, const std::vector<int64_t>& axes_b);
std::shared_ptr<NDArray> tensordot(
    const NDArray& a, const NDArray& b, int64_t axes = 2);

// Fused Activation GEMMs (matmul_act)
std::shared_ptr<NDArray> matmul_act(
    const NDArray& a, const NDArray& b,
    const std::shared_ptr<NDArray>& bias = nullptr,
    const std::string& activation = "identity",
    float alpha = 0.01f);

} // namespace linalg
} // namespace openkl
