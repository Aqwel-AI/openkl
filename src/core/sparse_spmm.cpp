#include "openkl/sparse/spmm.hpp"
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace openkl {
namespace sparse {

// ============================================================================
// Phase 237: SpMV Implementation
// ============================================================================

std::shared_ptr<NDArray> spmv(const CSRMatrix& A, const NDArray& x) {
    if (x.ndim() != 1 && !(x.ndim() == 2 && (x.shape()[0] == 1 || x.shape()[1] == 1))) {
        throw std::invalid_argument("spmv requires a 1D vector or 1D-like 2D array");
    }
    if (static_cast<int64_t>(x.size()) != A.cols()) {
        throw std::invalid_argument("Dimension mismatch in spmv: A.cols() != x.size()");
    }

    int64_t M = A.rows();
    DataType dt = A.dtype();
    auto y = NDArray::zeros({M}, dt, DeviceType::CPU);

    const int64_t* ind = A.indptr()->data<int64_t>();
    const int64_t* idx = A.indices()->data<int64_t>();

    if (dt == DataType::Float32) {
        const float* vals = A.values()->data<float>();
        const float* x_ptr = x.data<float>();
        float* y_ptr = y->data<float>();

        // Multi-threaded parallel row loop
        int64_t num_threads = std::min<int64_t>(8, std::max<int64_t>(1, M / 1024));
        if (num_threads <= 1) {
            for (int64_t i = 0; i < M; ++i) {
                float sum = 0.0f;
                for (int64_t k = ind[i]; k < ind[i + 1]; ++k) {
                    sum += vals[k] * x_ptr[idx[k]];
                }
                y_ptr[i] = sum;
            }
        } else {
            std::vector<std::thread> workers;
            int64_t chunk = (M + num_threads - 1) / num_threads;
            for (int64_t t = 0; t < num_threads; ++t) {
                int64_t r_start = t * chunk;
                int64_t r_end = std::min(M, r_start + chunk);
                if (r_start >= r_end) break;
                workers.emplace_back([&, r_start, r_end]() {
                    for (int64_t i = r_start; i < r_end; ++i) {
                        float sum = 0.0f;
                        for (int64_t k = ind[i]; k < ind[i + 1]; ++k) {
                            sum += vals[k] * x_ptr[idx[k]];
                        }
                        y_ptr[i] = sum;
                    }
                });
            }
            for (auto& w : workers) w.join();
        }
    } else {
        const double* vals = A.values()->data<double>();
        const double* x_ptr = x.data<double>();
        double* y_ptr = y->data<double>();

        int64_t num_threads = std::min<int64_t>(8, std::max<int64_t>(1, M / 1024));
        if (num_threads <= 1) {
            for (int64_t i = 0; i < M; ++i) {
                double sum = 0.0;
                for (int64_t k = ind[i]; k < ind[i + 1]; ++k) {
                    sum += vals[k] * x_ptr[idx[k]];
                }
                y_ptr[i] = sum;
            }
        } else {
            std::vector<std::thread> workers;
            int64_t chunk = (M + num_threads - 1) / num_threads;
            for (int64_t t = 0; t < num_threads; ++t) {
                int64_t r_start = t * chunk;
                int64_t r_end = std::min(M, r_start + chunk);
                if (r_start >= r_end) break;
                workers.emplace_back([&, r_start, r_end]() {
                    for (int64_t i = r_start; i < r_end; ++i) {
                        double sum = 0.0;
                        for (int64_t k = ind[i]; k < ind[i + 1]; ++k) {
                            sum += vals[k] * x_ptr[idx[k]];
                        }
                        y_ptr[i] = sum;
                    }
                });
            }
            for (auto& w : workers) w.join();
        }
    }
    return y;
}

// ============================================================================
// Phase 237: SpMM Implementation (Sparse x Dense)
// ============================================================================

std::shared_ptr<NDArray> spmm(const CSRMatrix& A, const NDArray& B) {
    if (B.ndim() != 2) {
        throw std::invalid_argument("spmm requires B to be a 2D dense NDArray");
    }
    if (B.shape()[0] != A.cols()) {
        throw std::invalid_argument("Dimension mismatch in spmm: A.cols() != B.shape()[0]");
    }

    int64_t M = A.rows();
    int64_t N = B.shape()[1];
    DataType dt = A.dtype();
    auto C = NDArray::zeros({M, N}, dt, DeviceType::CPU);

    const int64_t* ind = A.indptr()->data<int64_t>();
    const int64_t* idx = A.indices()->data<int64_t>();

    if (dt == DataType::Float32) {
        const float* vals = A.values()->data<float>();
        const float* b_ptr = B.data<float>();
        float* c_ptr = C->data<float>();

        int64_t num_threads = std::min<int64_t>(8, std::max<int64_t>(1, M / 128));
        auto worker_fn = [&](int64_t r_start, int64_t r_end) {
            for (int64_t i = r_start; i < r_end; ++i) {
                float* c_row = c_ptr + i * N;
                for (int64_t k = ind[i]; k < ind[i + 1]; ++k) {
                    int64_t col_A = idx[k];
                    float val_A = vals[k];
                    const float* b_row = b_ptr + col_A * N;
                    // Vectorized SIMD accumulate
                    #pragma unroll 4
                    for (int64_t j = 0; j < N; ++j) {
                        c_row[j] += val_A * b_row[j];
                    }
                }
            }
        };

        if (num_threads <= 1) {
            worker_fn(0, M);
        } else {
            std::vector<std::thread> workers;
            int64_t chunk = (M + num_threads - 1) / num_threads;
            for (int64_t t = 0; t < num_threads; ++t) {
                int64_t r_start = t * chunk;
                int64_t r_end = std::min(M, r_start + chunk);
                if (r_start >= r_end) break;
                workers.emplace_back(worker_fn, r_start, r_end);
            }
            for (auto& w : workers) w.join();
        }
    } else {
        const double* vals = A.values()->data<double>();
        const double* b_ptr = B.data<double>();
        double* c_ptr = C->data<double>();

        int64_t num_threads = std::min<int64_t>(8, std::max<int64_t>(1, M / 128));
        auto worker_fn = [&](int64_t r_start, int64_t r_end) {
            for (int64_t i = r_start; i < r_end; ++i) {
                double* c_row = c_ptr + i * N;
                for (int64_t k = ind[i]; k < ind[i + 1]; ++k) {
                    int64_t col_A = idx[k];
                    double val_A = vals[k];
                    const double* b_row = b_ptr + col_A * N;
                    #pragma unroll 4
                    for (int64_t j = 0; j < N; ++j) {
                        c_row[j] += val_A * b_row[j];
                    }
                }
            }
        };

        if (num_threads <= 1) {
            worker_fn(0, M);
        } else {
            std::vector<std::thread> workers;
            int64_t chunk = (M + num_threads - 1) / num_threads;
            for (int64_t t = 0; t < num_threads; ++t) {
                int64_t r_start = t * chunk;
                int64_t r_end = std::min(M, r_start + chunk);
                if (r_start >= r_end) break;
                workers.emplace_back(worker_fn, r_start, r_end);
            }
            for (auto& w : workers) w.join();
        }
    }
    return C;
}

// ============================================================================
// Phase 237: Dense x Sparse Matrix Multiplication (spmm_dense_sparse)
// ============================================================================

std::shared_ptr<NDArray> spmm_dense_sparse(const NDArray& B, const CSRMatrix& A) {
    if (B.ndim() != 2) {
        throw std::invalid_argument("spmm_dense_sparse requires B to be a 2D dense NDArray");
    }
    if (B.shape()[1] != A.rows()) {
        throw std::invalid_argument("Dimension mismatch in spmm_dense_sparse: B.shape()[1] != A.rows()");
    }

    int64_t M = B.shape()[0];
    int64_t K = B.shape()[1];
    int64_t N = A.cols();
    DataType dt = A.dtype();
    auto C = NDArray::zeros({M, N}, dt, DeviceType::CPU);

    const int64_t* ind = A.indptr()->data<int64_t>();
    const int64_t* idx = A.indices()->data<int64_t>();

    if (dt == DataType::Float32) {
        const float* vals = A.values()->data<float>();
        const float* b_ptr = B.data<float>();
        float* c_ptr = C->data<float>();

        for (int64_t i = 0; i < M; ++i) {
            float* c_row = c_ptr + i * N;
            for (int64_t j = 0; j < K; ++j) {
                float b_val = b_ptr[i * K + j];
                if (std::abs(b_val) < 1e-12f) continue;
                for (int64_t k = ind[j]; k < ind[j + 1]; ++k) {
                    c_row[idx[k]] += b_val * vals[k];
                }
            }
        }
    } else {
        const double* vals = A.values()->data<double>();
        const double* b_ptr = B.data<double>();
        double* c_ptr = C->data<double>();

        for (int64_t i = 0; i < M; ++i) {
            double* c_row = c_ptr + i * N;
            for (int64_t j = 0; j < K; ++j) {
                double b_val = b_ptr[i * K + j];
                if (std::abs(b_val) < 1e-12) continue;
                for (int64_t k = ind[j]; k < ind[j + 1]; ++k) {
                    c_row[idx[k]] += b_val * vals[k];
                }
            }
        }
    }
    return C;
}

// ============================================================================
// Phase 237: BSR Block-Sparse SpMM
// ============================================================================

std::shared_ptr<NDArray> bsr_spmm(const BSRMatrix& A, const NDArray& B) {
    if (B.ndim() != 2) {
        throw std::invalid_argument("bsr_spmm requires B to be a 2D dense NDArray");
    }
    if (B.shape()[0] != A.cols()) {
        throw std::invalid_argument("Dimension mismatch in bsr_spmm: A.cols() != B.shape()[0]");
    }

    int64_t M = A.rows();
    int64_t N = B.shape()[1];
    int64_t R = A.block_r();
    int64_t C_blk = A.block_c();
    int64_t num_block_rows = M / R;

    DataType dt = A.dtype();
    auto C = NDArray::zeros({M, N}, dt, DeviceType::CPU);

    const int64_t* ind = A.indptr()->data<int64_t>();
    const int64_t* idx = A.indices()->data<int64_t>();

    if (dt == DataType::Float32) {
        const float* blk_data = A.data()->data<float>();
        const float* b_ptr = B.data<float>();
        float* c_ptr = C->data<float>();

        for (int64_t bi = 0; bi < num_block_rows; ++bi) {
            for (int64_t k = ind[bi]; k < ind[bi + 1]; ++k) {
                int64_t bj = idx[k];
                const float* block = blk_data + k * (R * C_blk);
                const float* b_sub = b_ptr + bj * C_blk * N;
                for (int64_t r = 0; r < R; ++r) {
                    float* c_row = c_ptr + (bi * R + r) * N;
                    for (int64_t c = 0; c < C_blk; ++c) {
                        float w = block[r * C_blk + c];
                        const float* b_row = b_sub + c * N;
                        for (int64_t j = 0; j < N; ++j) {
                            c_row[j] += w * b_row[j];
                        }
                    }
                }
            }
        }
    } else {
        const double* blk_data = A.data()->data<double>();
        const double* b_ptr = B.data<double>();
        double* c_ptr = C->data<double>();

        for (int64_t bi = 0; bi < num_block_rows; ++bi) {
            for (int64_t k = ind[bi]; k < ind[bi + 1]; ++k) {
                int64_t bj = idx[k];
                const double* block = blk_data + k * (R * C_blk);
                const double* b_sub = b_ptr + bj * C_blk * N;
                for (int64_t r = 0; r < R; ++r) {
                    double* c_row = c_ptr + (bi * R + r) * N;
                    for (int64_t c = 0; c < C_blk; ++c) {
                        double w = block[r * C_blk + c];
                        const double* b_row = b_sub + c * N;
                        for (int64_t j = 0; j < N; ++j) {
                            c_row[j] += w * b_row[j];
                        }
                    }
                }
            }
        }
    }
    return C;
}

// ============================================================================
// Phase 238: SpGEMM (Sparse x Sparse Matrix Multiplication)
// ============================================================================

std::shared_ptr<CSRMatrix> spgemm(const CSRMatrix& A, const CSRMatrix& B) {
    if (A.cols() != B.rows()) {
        throw std::invalid_argument("Dimension mismatch in spgemm: A.cols() != B.rows()");
    }

    int64_t M = A.rows();
    int64_t N = B.cols();
    DataType dt = A.dtype();

    const int64_t* a_ind = A.indptr()->data<int64_t>();
    const int64_t* a_idx = A.indices()->data<int64_t>();
    const int64_t* b_ind = B.indptr()->data<int64_t>();
    const int64_t* b_idx = B.indices()->data<int64_t>();

    std::vector<int64_t> c_indptr(M + 1, 0);
    std::vector<int64_t> c_indices;
    std::vector<double> c_vals_f64;
    std::vector<float> c_vals_f32;

    std::vector<int64_t> marker(N, -1);
    std::vector<double> acc_f64(N, 0.0);
    std::vector<float> acc_f32(N, 0.0f);
    std::vector<int64_t> row_cols;

    int64_t cur_nnz = 0;
    if (dt == DataType::Float32) {
        const float* a_val = A.values()->data<float>();
        const float* b_val = B.values()->data<float>();

        for (int64_t i = 0; i < M; ++i) {
            c_indptr[i] = cur_nnz;
            row_cols.clear();

            for (int64_t ka = a_ind[i]; ka < a_ind[i + 1]; ++ka) {
                int64_t col_a = a_idx[ka];
                float va = a_val[ka];
                for (int64_t kb = b_ind[col_a]; kb < b_ind[col_a + 1]; ++kb) {
                    int64_t col_b = b_idx[kb];
                    float vb = b_val[kb];
                    if (marker[col_b] != i) {
                        marker[col_b] = i;
                        acc_f32[col_b] = va * vb;
                        row_cols.push_back(col_b);
                    } else {
                        acc_f32[col_b] += va * vb;
                    }
                }
            }

            // Sort column indices
            std::sort(row_cols.begin(), row_cols.end());

            for (int64_t c : row_cols) {
                float val = acc_f32[c];
                if (std::abs(val) > 1e-9f) {
                    c_indices.push_back(c);
                    c_vals_f32.push_back(val);
                    cur_nnz++;
                }
            }
        }
        c_indptr[M] = cur_nnz;

        auto v_arr = NDArray::from_raw_data(c_vals_f32.data(), {cur_nnz}, DataType::Float32);
        auto idx_arr = NDArray::from_raw_data(c_indices.data(), {cur_nnz}, DataType::Int64);
        auto ind_arr = NDArray::from_raw_data(c_indptr.data(), {M + 1}, DataType::Int64);
        return CSRMatrix::create(M, N, v_arr, idx_arr, ind_arr);
    } else {
        const double* a_val = A.values()->data<double>();
        const double* b_val = B.values()->data<double>();

        for (int64_t i = 0; i < M; ++i) {
            c_indptr[i] = cur_nnz;
            row_cols.clear();

            for (int64_t ka = a_ind[i]; ka < a_ind[i + 1]; ++ka) {
                int64_t col_a = a_idx[ka];
                double va = a_val[ka];
                for (int64_t kb = b_ind[col_a]; kb < b_ind[col_a + 1]; ++kb) {
                    int64_t col_b = b_idx[kb];
                    double vb = b_val[kb];
                    if (marker[col_b] != i) {
                        marker[col_b] = i;
                        acc_f64[col_b] = va * vb;
                        row_cols.push_back(col_b);
                    } else {
                        acc_f64[col_b] += va * vb;
                    }
                }
            }

            std::sort(row_cols.begin(), row_cols.end());

            for (int64_t c : row_cols) {
                double val = acc_f64[c];
                if (std::abs(val) > 1e-9) {
                    c_indices.push_back(c);
                    c_vals_f64.push_back(val);
                    cur_nnz++;
                }
            }
        }
        c_indptr[M] = cur_nnz;

        auto v_arr = NDArray::from_raw_data(c_vals_f64.data(), {cur_nnz}, DataType::Float64);
        auto idx_arr = NDArray::from_raw_data(c_indices.data(), {cur_nnz}, DataType::Int64);
        auto ind_arr = NDArray::from_raw_data(c_indptr.data(), {M + 1}, DataType::Int64);
        return CSRMatrix::create(M, N, v_arr, idx_arr, ind_arr);
    }
}

// ============================================================================
// Phase 238: Sparse Add (alpha * A + beta * B)
// ============================================================================

std::shared_ptr<CSRMatrix> sparse_add(const CSRMatrix& A, const CSRMatrix& B, double alpha, double beta) {
    if (A.rows() != B.rows() || A.cols() != B.cols()) {
        throw std::invalid_argument("Dimension mismatch in sparse_add: shapes must match");
    }

    int64_t M = A.rows();
    int64_t N = A.cols();
    DataType dt = A.dtype();

    const int64_t* a_ind = A.indptr()->data<int64_t>();
    const int64_t* a_idx = A.indices()->data<int64_t>();
    const int64_t* b_ind = B.indptr()->data<int64_t>();
    const int64_t* b_idx = B.indices()->data<int64_t>();

    std::vector<int64_t> c_indptr(M + 1, 0);
    std::vector<int64_t> c_indices;
    std::vector<double> c_vals_f64;
    std::vector<float> c_vals_f32;

    int64_t cur_nnz = 0;
    if (dt == DataType::Float32) {
        const float* a_val = A.values()->data<float>();
        const float* b_val = B.values()->data<float>();
        float a_scale = static_cast<float>(alpha);
        float b_scale = static_cast<float>(beta);

        for (int64_t i = 0; i < M; ++i) {
            c_indptr[i] = cur_nnz;
            int64_t ka = a_ind[i];
            int64_t ka_end = a_ind[i + 1];
            int64_t kb = b_ind[i];
            int64_t kb_end = b_ind[i + 1];

            while (ka < ka_end && kb < kb_end) {
                int64_t ca = a_idx[ka];
                int64_t cb = b_idx[kb];
                if (ca == cb) {
                    float sum = a_scale * a_val[ka] + b_scale * b_val[kb];
                    if (std::abs(sum) > 1e-9f) {
                        c_indices.push_back(ca);
                        c_vals_f32.push_back(sum);
                        cur_nnz++;
                    }
                    ka++;
                    kb++;
                } else if (ca < cb) {
                    float sum = a_scale * a_val[ka];
                    if (std::abs(sum) > 1e-9f) {
                        c_indices.push_back(ca);
                        c_vals_f32.push_back(sum);
                        cur_nnz++;
                    }
                    ka++;
                } else {
                    float sum = b_scale * b_val[kb];
                    if (std::abs(sum) > 1e-9f) {
                        c_indices.push_back(cb);
                        c_vals_f32.push_back(sum);
                        cur_nnz++;
                    }
                    kb++;
                }
            }
            while (ka < ka_end) {
                float sum = a_scale * a_val[ka];
                if (std::abs(sum) > 1e-9f) {
                    c_indices.push_back(a_idx[ka]);
                    c_vals_f32.push_back(sum);
                    cur_nnz++;
                }
                ka++;
            }
            while (kb < kb_end) {
                float sum = b_scale * b_val[kb];
                if (std::abs(sum) > 1e-9f) {
                    c_indices.push_back(b_idx[kb]);
                    c_vals_f32.push_back(sum);
                    cur_nnz++;
                }
                kb++;
            }
        }
        c_indptr[M] = cur_nnz;
        auto v_arr = NDArray::from_raw_data(c_vals_f32.data(), {cur_nnz}, DataType::Float32);
        auto idx_arr = NDArray::from_raw_data(c_indices.data(), {cur_nnz}, DataType::Int64);
        auto ind_arr = NDArray::from_raw_data(c_indptr.data(), {M + 1}, DataType::Int64);
        return CSRMatrix::create(M, N, v_arr, idx_arr, ind_arr);
    } else {
        const double* a_val = A.values()->data<double>();
        const double* b_val = B.values()->data<double>();

        for (int64_t i = 0; i < M; ++i) {
            c_indptr[i] = cur_nnz;
            int64_t ka = a_ind[i];
            int64_t ka_end = a_ind[i + 1];
            int64_t kb = b_ind[i];
            int64_t kb_end = b_ind[i + 1];

            while (ka < ka_end && kb < kb_end) {
                int64_t ca = a_idx[ka];
                int64_t cb = b_idx[kb];
                if (ca == cb) {
                    double sum = alpha * a_val[ka] + beta * b_val[kb];
                    if (std::abs(sum) > 1e-9) {
                        c_indices.push_back(ca);
                        c_vals_f64.push_back(sum);
                        cur_nnz++;
                    }
                    ka++;
                    kb++;
                } else if (ca < cb) {
                    double sum = alpha * a_val[ka];
                    if (std::abs(sum) > 1e-9) {
                        c_indices.push_back(ca);
                        c_vals_f64.push_back(sum);
                        cur_nnz++;
                    }
                    ka++;
                } else {
                    double sum = beta * b_val[kb];
                    if (std::abs(sum) > 1e-9) {
                        c_indices.push_back(cb);
                        c_vals_f64.push_back(sum);
                        cur_nnz++;
                    }
                    kb++;
                }
            }
            while (ka < ka_end) {
                double sum = alpha * a_val[ka];
                if (std::abs(sum) > 1e-9) {
                    c_indices.push_back(a_idx[ka]);
                    c_vals_f64.push_back(sum);
                    cur_nnz++;
                }
                ka++;
            }
            while (kb < kb_end) {
                double sum = beta * b_val[kb];
                if (std::abs(sum) > 1e-9) {
                    c_indices.push_back(b_idx[kb]);
                    c_vals_f64.push_back(sum);
                    cur_nnz++;
                }
                kb++;
            }
        }
        c_indptr[M] = cur_nnz;
        auto v_arr = NDArray::from_raw_data(c_vals_f64.data(), {cur_nnz}, DataType::Float64);
        auto idx_arr = NDArray::from_raw_data(c_indices.data(), {cur_nnz}, DataType::Int64);
        auto ind_arr = NDArray::from_raw_data(c_indptr.data(), {M + 1}, DataType::Int64);
        return CSRMatrix::create(M, N, v_arr, idx_arr, ind_arr);
    }
}

} // namespace sparse
} // namespace openkl
