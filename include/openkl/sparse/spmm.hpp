#pragma once

#include "openkl/sparse/sparse_matrix.hpp"
#include "openkl/compute/ndarray.hpp"
#include <memory>

namespace openkl {
namespace sparse {

// ============================================================================
// Phase 237: Hardware Sparse-Dense Matrix & Vector Multiplication (SpMM, SpMV)
// ============================================================================

/// Computes y = A * x where A is CSR sparse (M x K) and x is dense vector (K).
/// Returns dense NDArray of shape (M,).
std::shared_ptr<NDArray> spmv(const CSRMatrix& A, const NDArray& x);

/// Computes C = A * B where A is CSR sparse (M x K) and B is dense matrix (K x N).
/// Returns dense NDArray of shape (M, N).
std::shared_ptr<NDArray> spmm(const CSRMatrix& A, const NDArray& B);

/// Computes C = B * A where B is dense matrix (M x K) and A is CSR sparse (K x N).
/// Returns dense NDArray of shape (M, N).
std::shared_ptr<NDArray> spmm_dense_sparse(const NDArray& B, const CSRMatrix& A);

/// Computes C = A * B where A is BSR block-sparse (M x K) and B is dense matrix (K x N).
/// Returns dense NDArray of shape (M, N).
std::shared_ptr<NDArray> bsr_spmm(const BSRMatrix& A, const NDArray& B);

// ============================================================================
// Phase 238: Sparse-Sparse Matrix Multiplication (SpGEMM) & Sparse Add
// ============================================================================

/// Computes C = A * B where both A and B are CSR sparse matrices.
/// Implements Gustavson's two-stage algorithm with dense row accumulator.
std::shared_ptr<CSRMatrix> spgemm(const CSRMatrix& A, const CSRMatrix& B);

/// Computes C = alpha * A + beta * B where both A and B are CSR sparse matrices.
std::shared_ptr<CSRMatrix> sparse_add(const CSRMatrix& A, const CSRMatrix& B, double alpha = 1.0, double beta = 1.0);

} // namespace sparse
} // namespace openkl
