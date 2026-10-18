#include "openkl/sparse/graph.hpp"
#include "openkl/sparse/spmm.hpp"
#include <cmath>
#include <vector>
#include <stdexcept>
#include <algorithm>

namespace openkl {
namespace sparse {

// ============================================================================
// Phase 240: Graph Laplacian Implementation
// ============================================================================

std::shared_ptr<CSRMatrix> graph_laplacian(const CSRMatrix& adj, bool normalized) {
    if (adj.rows() != adj.cols()) {
        throw std::invalid_argument("graph_laplacian requires a square adjacency matrix");
    }
    int64_t N = adj.rows();
    DataType dt = adj.dtype();

    const int64_t* ind = adj.indptr()->data<int64_t>();
    const int64_t* idx = adj.indices()->data<int64_t>();

    if (!normalized) {
        // L = D - A
        if (dt == DataType::Float32) {
            std::vector<float> deg(N, 0.0f);
            const float* vals = adj.values()->data<float>();
            for (int64_t i = 0; i < N; ++i) {
                for (int64_t k = ind[i]; k < ind[i + 1]; ++k) {
                    deg[i] += vals[k];
                }
            }
            auto d_arr = NDArray::from_raw_data(deg.data(), {N}, DataType::Float32);
            auto D = CSRMatrix::diags(*d_arr);
            return sparse_add(*D, adj, 1.0, -1.0);
        } else {
            std::vector<double> deg(N, 0.0);
            const double* vals = adj.values()->data<double>();
            for (int64_t i = 0; i < N; ++i) {
                for (int64_t k = ind[i]; k < ind[i + 1]; ++k) {
                    deg[i] += vals[k];
                }
            }
            auto d_arr = NDArray::from_raw_data(deg.data(), {N}, DataType::Float64);
            auto D = CSRMatrix::diags(*d_arr);
            return sparse_add(*D, adj, 1.0, -1.0);
        }
    } else {
        // L_sym = I - D^(-1/2) * A * D^(-1/2)
        auto eye_mat = CSRMatrix::eye(N, dt);
        if (dt == DataType::Float32) {
            std::vector<float> deg(N, 0.0f);
            const float* vals = adj.values()->data<float>();
            for (int64_t i = 0; i < N; ++i) {
                for (int64_t k = ind[i]; k < ind[i + 1]; ++k) {
                    deg[i] += vals[k];
                }
            }
            std::vector<float> d_inv_sqrt(N, 0.0f);
            for (int64_t i = 0; i < N; ++i) {
                if (deg[i] > 1e-12f) d_inv_sqrt[i] = 1.0f / std::sqrt(deg[i]);
            }

            int64_t total_nnz = adj.nnz();
            std::vector<float> norm_vals(total_nnz);
            for (int64_t i = 0; i < N; ++i) {
                float di = d_inv_sqrt[i];
                for (int64_t k = ind[i]; k < ind[i + 1]; ++k) {
                    int64_t j = idx[k];
                    norm_vals[k] = di * vals[k] * d_inv_sqrt[j];
                }
            }
            auto v_arr = NDArray::from_raw_data(norm_vals.data(), {total_nnz}, DataType::Float32);
            auto norm_A = CSRMatrix::create(N, N, v_arr, adj.indices(), adj.indptr());
            return sparse_add(*eye_mat, *norm_A, 1.0, -1.0);
        } else {
            std::vector<double> deg(N, 0.0);
            const double* vals = adj.values()->data<double>();
            for (int64_t i = 0; i < N; ++i) {
                for (int64_t k = ind[i]; k < ind[i + 1]; ++k) {
                    deg[i] += vals[k];
                }
            }
            std::vector<double> d_inv_sqrt(N, 0.0);
            for (int64_t i = 0; i < N; ++i) {
                if (deg[i] > 1e-12) d_inv_sqrt[i] = 1.0 / std::sqrt(deg[i]);
            }

            int64_t total_nnz = adj.nnz();
            std::vector<double> norm_vals(total_nnz);
            for (int64_t i = 0; i < N; ++i) {
                double di = d_inv_sqrt[i];
                for (int64_t k = ind[i]; k < ind[i + 1]; ++k) {
                    int64_t j = idx[k];
                    norm_vals[k] = di * vals[k] * d_inv_sqrt[j];
                }
            }
            auto v_arr = NDArray::from_raw_data(norm_vals.data(), {total_nnz}, DataType::Float64);
            auto norm_A = CSRMatrix::create(N, N, v_arr, adj.indices(), adj.indptr());
            return sparse_add(*eye_mat, *norm_A, 1.0, -1.0);
        }
    }
}

// ============================================================================
// Phase 240: Kipf & Welling GCN Adjacency Normalization
// ============================================================================

std::shared_ptr<CSRMatrix> gcn_norm(const CSRMatrix& adj, bool add_self_loops) {
    if (adj.rows() != adj.cols()) {
        throw std::invalid_argument("gcn_norm requires a square adjacency matrix");
    }
    int64_t N = adj.rows();
    DataType dt = adj.dtype();

    std::shared_ptr<CSRMatrix> a_tilde;
    if (add_self_loops) {
        auto eye_mat = CSRMatrix::eye(N, dt);
        a_tilde = sparse_add(adj, *eye_mat, 1.0, 1.0);
    } else {
        a_tilde = CSRMatrix::create(N, N, adj.values(), adj.indices(), adj.indptr());
    }

    const int64_t* ind = a_tilde->indptr()->data<int64_t>();
    const int64_t* idx = a_tilde->indices()->data<int64_t>();
    int64_t total_nnz = a_tilde->nnz();

    if (dt == DataType::Float32) {
        std::vector<float> deg(N, 0.0f);
        const float* vals = a_tilde->values()->data<float>();
        for (int64_t i = 0; i < N; ++i) {
            for (int64_t k = ind[i]; k < ind[i + 1]; ++k) {
                deg[i] += vals[k];
            }
        }
        std::vector<float> d_inv_sqrt(N, 0.0f);
        for (int64_t i = 0; i < N; ++i) {
            if (deg[i] > 1e-12f) d_inv_sqrt[i] = 1.0f / std::sqrt(deg[i]);
        }

        std::vector<float> a_hat_vals(total_nnz);
        for (int64_t i = 0; i < N; ++i) {
            float di = d_inv_sqrt[i];
            for (int64_t k = ind[i]; k < ind[i + 1]; ++k) {
                int64_t j = idx[k];
                a_hat_vals[k] = di * vals[k] * d_inv_sqrt[j];
            }
        }
        auto v_arr = NDArray::from_raw_data(a_hat_vals.data(), {total_nnz}, DataType::Float32);
        return CSRMatrix::create(N, N, v_arr, a_tilde->indices(), a_tilde->indptr());
    } else {
        std::vector<double> deg(N, 0.0);
        const double* vals = a_tilde->values()->data<double>();
        for (int64_t i = 0; i < N; ++i) {
            for (int64_t k = ind[i]; k < ind[i + 1]; ++k) {
                deg[i] += vals[k];
            }
        }
        std::vector<double> d_inv_sqrt(N, 0.0);
        for (int64_t i = 0; i < N; ++i) {
            if (deg[i] > 1e-12) d_inv_sqrt[i] = 1.0 / std::sqrt(deg[i]);
        }

        std::vector<double> a_hat_vals(total_nnz);
        for (int64_t i = 0; i < N; ++i) {
            double di = d_inv_sqrt[i];
            for (int64_t k = ind[i]; k < ind[i + 1]; ++k) {
                int64_t j = idx[k];
                a_hat_vals[k] = di * vals[k] * d_inv_sqrt[j];
            }
        }
        auto v_arr = NDArray::from_raw_data(a_hat_vals.data(), {total_nnz}, DataType::Float64);
        return CSRMatrix::create(N, N, v_arr, a_tilde->indices(), a_tilde->indptr());
    }
}

// ============================================================================
// Phase 240: Adjacency From Edge Lists
// ============================================================================

std::shared_ptr<CSRMatrix> adjacency_from_edges(const NDArray& src,
                                                const NDArray& dst,
                                                const NDArray* weights,
                                                int64_t num_nodes,
                                                bool symmetric) {
    if (src.size() != dst.size()) {
        throw std::invalid_argument("src and dst edge arrays must have identical size");
    }
    int64_t num_edges = src.size();
    if (weights && static_cast<int64_t>(weights->size()) != num_edges) {
        throw std::invalid_argument("weights array size must match num_edges");
    }

    std::vector<int64_t> u(num_edges), v(num_edges);
    if (src.dtype() == DataType::Int64) {
        const int64_t* s = src.data<int64_t>();
        const int64_t* d = dst.data<int64_t>();
        for (int64_t i = 0; i < num_edges; ++i) {
            u[i] = s[i];
            v[i] = d[i];
        }
    } else if (src.dtype() == DataType::Int32) {
        const int32_t* s = src.data<int32_t>();
        const int32_t* d = dst.data<int32_t>();
        for (int64_t i = 0; i < num_edges; ++i) {
            u[i] = s[i];
            v[i] = d[i];
        }
    } else {
        throw std::invalid_argument("src and dst arrays must have Int32 or Int64 dtype");
    }

    int64_t max_node = -1;
    for (int64_t i = 0; i < num_edges; ++i) {
        if (u[i] > max_node) max_node = u[i];
        if (v[i] > max_node) max_node = v[i];
    }
    if (num_nodes <= 0) {
        num_nodes = max_node + 1;
    }

    std::vector<int64_t> coo_row;
    std::vector<int64_t> coo_col;
    std::vector<double> coo_w;

    for (int64_t i = 0; i < num_edges; ++i) {
        double w = 1.0;
        if (weights) {
            if (weights->dtype() == DataType::Float32) {
                w = static_cast<double>(weights->data<float>()[i]);
            } else {
                w = weights->data<double>()[i];
            }
        }
        coo_row.push_back(u[i]);
        coo_col.push_back(v[i]);
        coo_w.push_back(w);

        if (symmetric && u[i] != v[i]) {
            coo_row.push_back(v[i]);
            coo_col.push_back(u[i]);
            coo_w.push_back(w);
        }
    }

    int64_t total_coo = coo_row.size();
    auto r_arr = NDArray::from_raw_data(coo_row.data(), {total_coo}, DataType::Int64);
    auto c_arr = NDArray::from_raw_data(coo_col.data(), {total_coo}, DataType::Int64);
    auto w_arr = NDArray::from_raw_data(coo_w.data(), {total_coo}, DataType::Float64);

    auto coo = COOMatrix::create(num_nodes, num_nodes, w_arr, r_arr, c_arr);
    return coo->to_csr();
}

} // namespace sparse
} // namespace openkl
