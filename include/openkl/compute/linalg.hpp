#pragma once

#include "openkl/ndarray.hpp"
#include <vector>
#include <string>
#include <tuple>
#include <memory>

namespace openkl {
namespace linalg {

// Phase 121: Hardware BLAS / GEMM Integration (Apple MPS & Accelerate & cuBLAS)
std::shared_ptr<NDArray> matmul(const NDArray& a, const NDArray& b);
std::shared_ptr<NDArray> dot(const NDArray& a, const NDArray& b);

// Phase 122: Batch Matrix Multiplication & Higher-Order Contractions
std::shared_ptr<NDArray> bmm(const NDArray& a, const NDArray& b);

// Phase 123: Cholesky & LU Decomposition
std::shared_ptr<NDArray> cholesky(const NDArray& a, bool upper = false);
std::tuple<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> lu(const NDArray& a);

// Phase 124: Singular Value Decomposition (SVD)
std::tuple<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> svd(
    const NDArray& a, bool full_matrices = true, bool compute_uv = true);

// Phase 125: QR Factorization
std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> qr(
    const NDArray& a, const std::string& mode = "reduced");

// Phase 126: Eigenvalue & Eigenvector Solvers
std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> eigh(
    const NDArray& a, const std::string& uplo = "L");
std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>> eig(
    const NDArray& a);

// Phase 127: Matrix Inversion, Pseudo-Inverse & Invariants
std::shared_ptr<NDArray> inv(const NDArray& a);
std::shared_ptr<NDArray> pinv(const NDArray& a, double rcond = 1e-15);
double det(const NDArray& a);
int64_t matrix_rank(const NDArray& a, double tol = -1.0);
double cond(const NDArray& a, const std::string& p = "2");

// Phase 128: Linear System Solvers & Least Squares
std::shared_ptr<NDArray> solve(const NDArray& a, const NDArray& b);
std::tuple<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>, int64_t, std::shared_ptr<NDArray>> lstsq(
    const NDArray& a, const NDArray& b, double rcond = -1.0);

// Phase 129: Einstein Summation Convention
std::shared_ptr<NDArray> einsum(const std::string& subscripts, const std::vector<std::shared_ptr<NDArray>>& operands);

// Phase 130: Vector & Matrix Norms
std::shared_ptr<NDArray> norm(
    const NDArray& a, const std::string& ord = "fro", const std::vector<int64_t>& axis = {}, bool keepdims = false);

} // namespace linalg
} // namespace openkl
