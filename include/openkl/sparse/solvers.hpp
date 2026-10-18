#pragma once

#include "openkl/sparse/sparse_matrix.hpp"
#include "openkl/compute/ndarray.hpp"
#include <memory>
#include <string>

namespace openkl {
namespace sparse {

// ============================================================================
// Phase 239: Iterative Krylov Subspace Sparse Linear Solvers
// ============================================================================

struct SolverResult {
    std::shared_ptr<NDArray> x;
    int64_t iterations{0};
    double residual_norm{0.0};
    bool converged{false};
};

/// Solves symmetric positive-definite system A * x = b using Conjugate Gradient.
/// Supports "none" or "jacobi" diagonal preconditioning.
SolverResult conjugate_gradient(const CSRMatrix& A,
                                const NDArray& b,
                                const NDArray* x0 = nullptr,
                                double tol = 1e-6,
                                int64_t maxiter = 1000,
                                const std::string& precond = "none");

/// Solves general unsymmetric system A * x = b using Biconjugate Gradient Stabilized (BiCGSTAB).
/// Supports "none" or "jacobi" diagonal preconditioning.
SolverResult bicgstab(const CSRMatrix& A,
                      const NDArray& b,
                      const NDArray* x0 = nullptr,
                      double tol = 1e-6,
                      int64_t maxiter = 1000,
                      const std::string& precond = "none");

} // namespace sparse
} // namespace openkl
