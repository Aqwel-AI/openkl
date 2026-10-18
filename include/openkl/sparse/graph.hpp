#pragma once

#include "openkl/sparse/sparse_matrix.hpp"
#include <memory>

namespace openkl {
namespace sparse {

// ============================================================================
// Phase 240: Graph Neural Network Algebra & Sparse Graph Convolutions
// ============================================================================

/// Computes Graph Laplacian matrix L.
/// If normalized == false: L = D - A
/// If normalized == true:  L_sym = I - D^(-1/2) * A * D^(-1/2)
std::shared_ptr<CSRMatrix> graph_laplacian(const CSRMatrix& adj, bool normalized = true);

/// Computes Kipf & Welling GCN normalized adjacency matrix:
/// A_hat = D_tilde^(-1/2) * (A + I_N) * D_tilde^(-1/2)
std::shared_ptr<CSRMatrix> gcn_norm(const CSRMatrix& adj, bool add_self_loops = true);

/// Constructs CSR adjacency matrix from graph edge lists (src, dst, optional weights).
std::shared_ptr<CSRMatrix> adjacency_from_edges(const NDArray& src,
                                                const NDArray& dst,
                                                const NDArray* weights = nullptr,
                                                int64_t num_nodes = -1,
                                                bool symmetric = false);

} // namespace sparse
} // namespace openkl
