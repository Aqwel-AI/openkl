#include "openkl/sparse/sparse_matrix.hpp"
#include "openkl/sparse/spmm.hpp"
#include <cmath>
#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace openkl {
namespace sparse {

// ============================================================================
// CSRMatrix Implementation
// ============================================================================

CSRMatrix::CSRMatrix(int64_t rows, int64_t cols,
                     std::shared_ptr<NDArray> values,
                     std::shared_ptr<NDArray> indices,
                     std::shared_ptr<NDArray> indptr)
    : rows_(rows), cols_(cols),
      values_(std::move(values)),
      indices_(std::move(indices)),
      indptr_(std::move(indptr)) {
    if (rows_ < 0 || cols_ < 0) {
        throw std::invalid_argument("CSRMatrix dimensions must be non-negative");
    }
}

std::shared_ptr<CSRMatrix> CSRMatrix::create(int64_t rows, int64_t cols,
                                             std::shared_ptr<NDArray> values,
                                             std::shared_ptr<NDArray> indices,
                                             std::shared_ptr<NDArray> indptr) {
    return std::make_shared<CSRMatrix>(rows, cols, std::move(values), std::move(indices), std::move(indptr));
}

int64_t CSRMatrix::nnz() const noexcept {
    return values_ ? static_cast<int64_t>(values_->size()) : 0;
}

DataType CSRMatrix::dtype() const noexcept {
    return values_ ? values_->dtype() : DataType::Float64;
}

std::shared_ptr<CSRMatrix> CSRMatrix::from_dense(const NDArray& dense, double atol) {
    if (dense.ndim() != 2) {
        throw std::invalid_argument("CSRMatrix::from_dense requires a 2D NDArray");
    }
    int64_t M = dense.shape()[0];
    int64_t N = dense.shape()[1];
    DataType dt = dense.dtype();

    std::vector<int64_t> indptr_vec(M + 1, 0);
    std::vector<int64_t> indices_vec;
    std::vector<double> values_f64;
    std::vector<float> values_f32;

    int64_t count = 0;
    if (dt == DataType::Float32) {
        const float* ptr = dense.data<float>();
        for (int64_t i = 0; i < M; ++i) {
            indptr_vec[i] = count;
            for (int64_t j = 0; j < N; ++j) {
                float val = ptr[i * N + j];
                if (std::abs(val) > static_cast<float>(atol)) {
                    values_f32.push_back(val);
                    indices_vec.push_back(j);
                    count++;
                }
            }
        }
        indptr_vec[M] = count;

        auto vals_arr = NDArray::from_raw_data(values_f32.data(), {count}, DataType::Float32);
        auto idx_arr = NDArray::from_raw_data(indices_vec.data(), {count}, DataType::Int64);
        auto ind_arr = NDArray::from_raw_data(indptr_vec.data(), {M + 1}, DataType::Int64);
        return create(M, N, vals_arr, idx_arr, ind_arr);
    } else {
        const double* ptr = dense.data<double>();
        for (int64_t i = 0; i < M; ++i) {
            indptr_vec[i] = count;
            for (int64_t j = 0; j < N; ++j) {
                double val = ptr[i * N + j];
                if (std::abs(val) > atol) {
                    values_f64.push_back(val);
                    indices_vec.push_back(j);
                    count++;
                }
            }
        }
        indptr_vec[M] = count;

        auto vals_arr = NDArray::from_raw_data(values_f64.data(), {count}, DataType::Float64);
        auto idx_arr = NDArray::from_raw_data(indices_vec.data(), {count}, DataType::Int64);
        auto ind_arr = NDArray::from_raw_data(indptr_vec.data(), {M + 1}, DataType::Int64);
        return create(M, N, vals_arr, idx_arr, ind_arr);
    }
}

std::shared_ptr<CSRMatrix> CSRMatrix::eye(int64_t n, DataType dtype) {
    if (n < 0) throw std::invalid_argument("Dimension n must be non-negative");
    std::vector<int64_t> idx(n), ind(n + 1);
    for (int64_t i = 0; i < n; ++i) {
        idx[i] = i;
        ind[i] = i;
    }
    ind[n] = n;

    auto idx_arr = NDArray::from_raw_data(idx.data(), {n}, DataType::Int64);
    auto ind_arr = NDArray::from_raw_data(ind.data(), {n + 1}, DataType::Int64);

    if (dtype == DataType::Float32) {
        std::vector<float> vals(n, 1.0f);
        auto vals_arr = NDArray::from_raw_data(vals.data(), {n}, DataType::Float32);
        return create(n, n, vals_arr, idx_arr, ind_arr);
    } else {
        std::vector<double> vals(n, 1.0);
        auto vals_arr = NDArray::from_raw_data(vals.data(), {n}, DataType::Float64);
        return create(n, n, vals_arr, idx_arr, ind_arr);
    }
}

std::shared_ptr<CSRMatrix> CSRMatrix::diags(const NDArray& diag_vals, int64_t offset) {
    int64_t n = diag_vals.size();
    int64_t total_dim = n + std::abs(offset);
    DataType dt = diag_vals.dtype();

    std::vector<int64_t> indptr(total_dim + 1, 0);
    std::vector<int64_t> indices;
    indices.reserve(n);

    int64_t r_start = (offset < 0) ? -offset : 0;
    int64_t c_start = (offset > 0) ? offset : 0;

    int64_t cur_nnz = 0;
    for (int64_t i = 0; i < total_dim; ++i) {
        indptr[i] = cur_nnz;
        if (i >= r_start && i < r_start + n) {
            indices.push_back(c_start + (i - r_start));
            cur_nnz++;
        }
    }
    indptr[total_dim] = cur_nnz;

    auto idx_arr = NDArray::from_raw_data(indices.data(), {n}, DataType::Int64);
    auto ind_arr = NDArray::from_raw_data(indptr.data(), {total_dim + 1}, DataType::Int64);
    auto vals_arr = NDArray::from_raw_data(diag_vals.raw_data(), {n}, dt);

    return create(total_dim, total_dim, vals_arr, idx_arr, ind_arr);
}

std::shared_ptr<NDArray> CSRMatrix::to_dense() const {
    auto dense = NDArray::zeros({rows_, cols_}, dtype(), DeviceType::CPU);
    const int64_t* ind_ptr = indptr_->data<int64_t>();
    const int64_t* idx_ptr = indices_->data<int64_t>();

    if (dtype() == DataType::Float32) {
        float* d_ptr = dense->data<float>();
        const float* v_ptr = values_->data<float>();
        for (int64_t i = 0; i < rows_; ++i) {
            for (int64_t k = ind_ptr[i]; k < ind_ptr[i + 1]; ++k) {
                int64_t j = idx_ptr[k];
                if (j >= 0 && j < cols_) {
                    d_ptr[i * cols_ + j] = v_ptr[k];
                }
            }
        }
    } else {
        double* d_ptr = dense->data<double>();
        const double* v_ptr = values_->data<double>();
        for (int64_t i = 0; i < rows_; ++i) {
            for (int64_t k = ind_ptr[i]; k < ind_ptr[i + 1]; ++k) {
                int64_t j = idx_ptr[k];
                if (j >= 0 && j < cols_) {
                    d_ptr[i * cols_ + j] = v_ptr[k];
                }
            }
        }
    }
    return dense;
}

std::shared_ptr<COOMatrix> CSRMatrix::to_coo() const {
    int64_t total_nnz = nnz();
    std::vector<int64_t> row_indices(total_nnz);
    const int64_t* ind_ptr = indptr_->data<int64_t>();

    for (int64_t i = 0; i < rows_; ++i) {
        for (int64_t k = ind_ptr[i]; k < ind_ptr[i + 1]; ++k) {
            row_indices[k] = i;
        }
    }
    auto row_arr = NDArray::from_raw_data(row_indices.data(), {total_nnz}, DataType::Int64);
    return COOMatrix::create(rows_, cols_, values_, row_arr, indices_);
}

std::shared_ptr<CSCMatrix> CSRMatrix::to_csc() const {
    int64_t total_nnz = nnz();
    std::vector<int64_t> csc_indptr(cols_ + 1, 0);
    const int64_t* csr_idx = indices_->data<int64_t>();
    const int64_t* csr_ind = indptr_->data<int64_t>();

    for (int64_t k = 0; k < total_nnz; ++k) {
        csc_indptr[csr_idx[k] + 1]++;
    }
    for (int64_t j = 0; j < cols_; ++j) {
        csc_indptr[j + 1] += csc_indptr[j];
    }

    std::vector<int64_t> current_col_pos = csc_indptr;
    std::vector<int64_t> csc_indices(total_nnz);

    if (dtype() == DataType::Float32) {
        std::vector<float> csc_values(total_nnz);
        const float* csr_val = values_->data<float>();
        for (int64_t i = 0; i < rows_; ++i) {
            for (int64_t k = csr_ind[i]; k < csr_ind[i + 1]; ++k) {
                int64_t col = csr_idx[k];
                int64_t dest = current_col_pos[col]++;
                csc_indices[dest] = i;
                csc_values[dest] = csr_val[k];
            }
        }
        auto v_arr = NDArray::from_raw_data(csc_values.data(), {total_nnz}, DataType::Float32);
        auto idx_arr = NDArray::from_raw_data(csc_indices.data(), {total_nnz}, DataType::Int64);
        auto ind_arr = NDArray::from_raw_data(csc_indptr.data(), {cols_ + 1}, DataType::Int64);
        return CSCMatrix::create(rows_, cols_, v_arr, idx_arr, ind_arr);
    } else {
        std::vector<double> csc_values(total_nnz);
        const double* csr_val = values_->data<double>();
        for (int64_t i = 0; i < rows_; ++i) {
            for (int64_t k = csr_ind[i]; k < csr_ind[i + 1]; ++k) {
                int64_t col = csr_idx[k];
                int64_t dest = current_col_pos[col]++;
                csc_indices[dest] = i;
                csc_values[dest] = csr_val[k];
            }
        }
        auto v_arr = NDArray::from_raw_data(csc_values.data(), {total_nnz}, DataType::Float64);
        auto idx_arr = NDArray::from_raw_data(csc_indices.data(), {total_nnz}, DataType::Int64);
        auto ind_arr = NDArray::from_raw_data(csc_indptr.data(), {cols_ + 1}, DataType::Int64);
        return CSCMatrix::create(rows_, cols_, v_arr, idx_arr, ind_arr);
    }
}

std::shared_ptr<CSRMatrix> CSRMatrix::transpose() const {
    auto csc = to_csc();
    return create(cols_, rows_, csc->values(), csc->indices(), csc->indptr());
}

std::shared_ptr<CSRMatrix> CSRMatrix::scale(double alpha) const {
    int64_t total_nnz = nnz();
    if (dtype() == DataType::Float32) {
        std::vector<float> scaled(total_nnz);
        const float* v = values_->data<float>();
        for (int64_t i = 0; i < total_nnz; ++i) scaled[i] = v[i] * static_cast<float>(alpha);
        auto v_arr = NDArray::from_raw_data(scaled.data(), {total_nnz}, DataType::Float32);
        return create(rows_, cols_, v_arr, indices_, indptr_);
    } else {
        std::vector<double> scaled(total_nnz);
        const double* v = values_->data<double>();
        for (int64_t i = 0; i < total_nnz; ++i) scaled[i] = v[i] * alpha;
        auto v_arr = NDArray::from_raw_data(scaled.data(), {total_nnz}, DataType::Float64);
        return create(rows_, cols_, v_arr, indices_, indptr_);
    }
}

std::shared_ptr<CSRMatrix> CSRMatrix::add(const CSRMatrix& other, double alpha, double beta) const {
    return sparse_add(*this, other, alpha, beta);
}

std::shared_ptr<CSRMatrix> CSRMatrix::slice_rows(int64_t start_row, int64_t end_row) const {
    if (start_row < 0) start_row = 0;
    if (end_row > rows_) end_row = rows_;
    if (start_row >= end_row) {
        auto zero_ind = NDArray::zeros({1}, DataType::Int64);
        auto empty_v = NDArray::zeros({0}, dtype());
        auto empty_idx = NDArray::zeros({0}, DataType::Int64);
        return create(0, cols_, empty_v, empty_idx, zero_ind);
    }

    int64_t new_rows = end_row - start_row;
    const int64_t* ind_ptr = indptr_->data<int64_t>();
    int64_t k_start = ind_ptr[start_row];
    int64_t k_end = ind_ptr[end_row];
    int64_t new_nnz = k_end - k_start;

    std::vector<int64_t> new_indptr(new_rows + 1);
    for (int64_t i = 0; i <= new_rows; ++i) {
        new_indptr[i] = ind_ptr[start_row + i] - k_start;
    }

    const int64_t* idx_ptr = indices_->data<int64_t>();
    std::vector<int64_t> new_indices(idx_ptr + k_start, idx_ptr + k_end);

    std::shared_ptr<NDArray> new_vals;
    if (dtype() == DataType::Float32) {
        const float* v_ptr = values_->data<float>();
        new_vals = NDArray::from_raw_data(v_ptr + k_start, {new_nnz}, DataType::Float32);
    } else {
        const double* v_ptr = values_->data<double>();
        new_vals = NDArray::from_raw_data(v_ptr + k_start, {new_nnz}, DataType::Float64);
    }
    auto ind_arr = NDArray::from_raw_data(new_indptr.data(), {new_rows + 1}, DataType::Int64);
    auto idx_arr = NDArray::from_raw_data(new_indices.data(), {new_nnz}, DataType::Int64);

    return create(new_rows, cols_, new_vals, idx_arr, ind_arr);
}

std::shared_ptr<BSRMatrix> CSRMatrix::to_bsr(int64_t block_r, int64_t block_c) const {
    if (block_r <= 0 || block_c <= 0) {
        throw std::invalid_argument("Block sizes must be positive");
    }
    if (rows_ % block_r != 0 || cols_ % block_c != 0) {
        throw std::invalid_argument("Matrix dimensions must be divisible by block sizes");
    }

    int64_t num_block_rows = rows_ / block_r;
    int64_t num_block_cols = cols_ / block_c;

    auto dense = to_dense();
    std::vector<int64_t> bsr_indptr(num_block_rows + 1, 0);
    std::vector<int64_t> bsr_indices;
    std::vector<double> block_data_f64;
    std::vector<float> block_data_f32;

    int64_t count_blocks = 0;
    if (dtype() == DataType::Float32) {
        const float* d = dense->data<float>();
        for (int64_t bi = 0; bi < num_block_rows; ++bi) {
            bsr_indptr[bi] = count_blocks;
            for (int64_t bj = 0; bj < num_block_cols; ++bj) {
                bool has_nonzero = false;
                for (int64_t r = 0; r < block_r && !has_nonzero; ++r) {
                    for (int64_t c = 0; c < block_c; ++c) {
                        int64_t gi = bi * block_r + r;
                        int64_t gj = bj * block_c + c;
                        if (std::abs(d[gi * cols_ + gj]) > 1e-9f) {
                            has_nonzero = true;
                            break;
                        }
                    }
                }
                if (has_nonzero) {
                    bsr_indices.push_back(bj);
                    for (int64_t r = 0; r < block_r; ++r) {
                        for (int64_t c = 0; c < block_c; ++c) {
                            int64_t gi = bi * block_r + r;
                            int64_t gj = bj * block_c + c;
                            block_data_f32.push_back(d[gi * cols_ + gj]);
                        }
                    }
                    count_blocks++;
                }
            }
        }
        bsr_indptr[num_block_rows] = count_blocks;
        auto data_arr = NDArray::from_raw_data(block_data_f32.data(), {count_blocks, block_r, block_c}, DataType::Float32);
        auto idx_arr = NDArray::from_raw_data(bsr_indices.data(), {count_blocks}, DataType::Int64);
        auto ind_arr = NDArray::from_raw_data(bsr_indptr.data(), {num_block_rows + 1}, DataType::Int64);
        return BSRMatrix::create(rows_, cols_, block_r, block_c, data_arr, idx_arr, ind_arr);
    } else {
        const double* d = dense->data<double>();
        for (int64_t bi = 0; bi < num_block_rows; ++bi) {
            bsr_indptr[bi] = count_blocks;
            for (int64_t bj = 0; bj < num_block_cols; ++bj) {
                bool has_nonzero = false;
                for (int64_t r = 0; r < block_r && !has_nonzero; ++r) {
                    for (int64_t c = 0; c < block_c; ++c) {
                        int64_t gi = bi * block_r + r;
                        int64_t gj = bj * block_c + c;
                        if (std::abs(d[gi * cols_ + gj]) > 1e-9) {
                            has_nonzero = true;
                            break;
                        }
                    }
                }
                if (has_nonzero) {
                    bsr_indices.push_back(bj);
                    for (int64_t r = 0; r < block_r; ++r) {
                        for (int64_t c = 0; c < block_c; ++c) {
                            int64_t gi = bi * block_r + r;
                            int64_t gj = bj * block_c + c;
                            block_data_f64.push_back(d[gi * cols_ + gj]);
                        }
                    }
                    count_blocks++;
                }
            }
        }
        bsr_indptr[num_block_rows] = count_blocks;
        auto data_arr = NDArray::from_raw_data(block_data_f64.data(), {count_blocks, block_r, block_c}, DataType::Float64);
        auto idx_arr = NDArray::from_raw_data(bsr_indices.data(), {count_blocks}, DataType::Int64);
        auto ind_arr = NDArray::from_raw_data(bsr_indptr.data(), {num_block_rows + 1}, DataType::Int64);
        return BSRMatrix::create(rows_, cols_, block_r, block_c, data_arr, idx_arr, ind_arr);
    }
}

// ============================================================================
// CSCMatrix Implementation
// ============================================================================

CSCMatrix::CSCMatrix(int64_t rows, int64_t cols,
                     std::shared_ptr<NDArray> values,
                     std::shared_ptr<NDArray> indices,
                     std::shared_ptr<NDArray> indptr)
    : rows_(rows), cols_(cols),
      values_(std::move(values)),
      indices_(std::move(indices)),
      indptr_(std::move(indptr)) {}

std::shared_ptr<CSCMatrix> CSCMatrix::create(int64_t rows, int64_t cols,
                                             std::shared_ptr<NDArray> values,
                                             std::shared_ptr<NDArray> indices,
                                             std::shared_ptr<NDArray> indptr) {
    return std::make_shared<CSCMatrix>(rows, cols, std::move(values), std::move(indices), std::move(indptr));
}

int64_t CSCMatrix::nnz() const noexcept {
    return values_ ? static_cast<int64_t>(values_->size()) : 0;
}

DataType CSCMatrix::dtype() const noexcept {
    return values_ ? values_->dtype() : DataType::Float64;
}

std::shared_ptr<CSCMatrix> CSCMatrix::from_dense(const NDArray& dense, double atol) {
    auto csr = CSRMatrix::from_dense(dense, atol);
    return csr->to_csc();
}

std::shared_ptr<NDArray> CSCMatrix::to_dense() const {
    auto dense = NDArray::zeros({rows_, cols_}, dtype(), DeviceType::CPU);
    const int64_t* ind_ptr = indptr_->data<int64_t>();
    const int64_t* idx_ptr = indices_->data<int64_t>();

    if (dtype() == DataType::Float32) {
        float* d_ptr = dense->data<float>();
        const float* v_ptr = values_->data<float>();
        for (int64_t j = 0; j < cols_; ++j) {
            for (int64_t k = ind_ptr[j]; k < ind_ptr[j + 1]; ++k) {
                int64_t i = idx_ptr[k];
                if (i >= 0 && i < rows_) {
                    d_ptr[i * cols_ + j] = v_ptr[k];
                }
            }
        }
    } else {
        double* d_ptr = dense->data<double>();
        const double* v_ptr = values_->data<double>();
        for (int64_t j = 0; j < cols_; ++j) {
            for (int64_t k = ind_ptr[j]; k < ind_ptr[j + 1]; ++k) {
                int64_t i = idx_ptr[k];
                if (i >= 0 && i < rows_) {
                    d_ptr[i * cols_ + j] = v_ptr[k];
                }
            }
        }
    }
    return dense;
}

std::shared_ptr<CSRMatrix> CSCMatrix::to_csr() const {
    auto coo = to_coo();
    return coo->to_csr();
}

std::shared_ptr<COOMatrix> CSCMatrix::to_coo() const {
    int64_t total_nnz = nnz();
    std::vector<int64_t> col_indices(total_nnz);
    const int64_t* ind_ptr = indptr_->data<int64_t>();

    for (int64_t j = 0; j < cols_; ++j) {
        for (int64_t k = ind_ptr[j]; k < ind_ptr[j + 1]; ++k) {
            col_indices[k] = j;
        }
    }
    auto col_arr = NDArray::from_raw_data(col_indices.data(), {total_nnz}, DataType::Int64);
    return COOMatrix::create(rows_, cols_, values_, indices_, col_arr);
}

// ============================================================================
// COOMatrix Implementation
// ============================================================================

COOMatrix::COOMatrix(int64_t rows, int64_t cols,
                     std::shared_ptr<NDArray> data,
                     std::shared_ptr<NDArray> row,
                     std::shared_ptr<NDArray> col)
    : rows_(rows), cols_(cols),
      data_(std::move(data)),
      row_(std::move(row)),
      col_(std::move(col)) {}

std::shared_ptr<COOMatrix> COOMatrix::create(int64_t rows, int64_t cols,
                                             std::shared_ptr<NDArray> data,
                                             std::shared_ptr<NDArray> row,
                                             std::shared_ptr<NDArray> col) {
    return std::make_shared<COOMatrix>(rows, cols, std::move(data), std::move(row), std::move(col));
}

int64_t COOMatrix::nnz() const noexcept {
    return data_ ? static_cast<int64_t>(data_->size()) : 0;
}

DataType COOMatrix::dtype() const noexcept {
    return data_ ? data_->dtype() : DataType::Float64;
}

std::shared_ptr<COOMatrix> COOMatrix::from_dense(const NDArray& dense, double atol) {
    auto csr = CSRMatrix::from_dense(dense, atol);
    return csr->to_coo();
}

std::shared_ptr<NDArray> COOMatrix::to_dense() const {
    auto dense = NDArray::zeros({rows_, cols_}, dtype(), DeviceType::CPU);
    int64_t total_nnz = nnz();
    const int64_t* r_ptr = row_->data<int64_t>();
    const int64_t* c_ptr = col_->data<int64_t>();

    if (dtype() == DataType::Float32) {
        float* d_ptr = dense->data<float>();
        const float* v_ptr = data_->data<float>();
        for (int64_t k = 0; k < total_nnz; ++k) {
            d_ptr[r_ptr[k] * cols_ + c_ptr[k]] += v_ptr[k];
        }
    } else {
        double* d_ptr = dense->data<double>();
        const double* v_ptr = data_->data<double>();
        for (int64_t k = 0; k < total_nnz; ++k) {
            d_ptr[r_ptr[k] * cols_ + c_ptr[k]] += v_ptr[k];
        }
    }
    return dense;
}

std::shared_ptr<CSRMatrix> COOMatrix::to_csr() const {
    int64_t total_nnz = nnz();
    std::vector<int64_t> perm(total_nnz);
    std::iota(perm.begin(), perm.end(), 0);

    const int64_t* r_ptr = row_->data<int64_t>();
    const int64_t* c_ptr = col_->data<int64_t>();

    // Sort entries by row, then by column
    std::sort(perm.begin(), perm.end(), [&](int64_t a, int64_t b) {
        if (r_ptr[a] != r_ptr[b]) return r_ptr[a] < r_ptr[b];
        return c_ptr[a] < c_ptr[b];
    });

    std::vector<int64_t> csr_indptr(rows_ + 1, 0);
    std::vector<int64_t> csr_indices(total_nnz);

    for (int64_t k = 0; k < total_nnz; ++k) {
        csr_indptr[r_ptr[perm[k]] + 1]++;
        csr_indices[k] = c_ptr[perm[k]];
    }
    for (int64_t i = 0; i < rows_; ++i) {
        csr_indptr[i + 1] += csr_indptr[i];
    }

    std::shared_ptr<NDArray> v_arr;
    if (dtype() == DataType::Float32) {
        std::vector<float> csr_vals(total_nnz);
        const float* src_val = data_->data<float>();
        for (int64_t k = 0; k < total_nnz; ++k) {
            csr_vals[k] = src_val[perm[k]];
        }
        v_arr = NDArray::from_raw_data(csr_vals.data(), {total_nnz}, DataType::Float32);
    } else {
        std::vector<double> csr_vals(total_nnz);
        const double* src_val = data_->data<double>();
        for (int64_t k = 0; k < total_nnz; ++k) {
            csr_vals[k] = src_val[perm[k]];
        }
        v_arr = NDArray::from_raw_data(csr_vals.data(), {total_nnz}, DataType::Float64);
    }
    auto idx_arr = NDArray::from_raw_data(csr_indices.data(), {total_nnz}, DataType::Int64);
    auto ind_arr = NDArray::from_raw_data(csr_indptr.data(), {rows_ + 1}, DataType::Int64);
    return CSRMatrix::create(rows_, cols_, v_arr, idx_arr, ind_arr);
}

std::shared_ptr<CSCMatrix> COOMatrix::to_csc() const {
    return to_csr()->to_csc();
}

// ============================================================================
// BSRMatrix Implementation
// ============================================================================

BSRMatrix::BSRMatrix(int64_t rows, int64_t cols,
                     int64_t block_r, int64_t block_c,
                     std::shared_ptr<NDArray> data,
                     std::shared_ptr<NDArray> indices,
                     std::shared_ptr<NDArray> indptr)
    : rows_(rows), cols_(cols),
      block_r_(block_r), block_c_(block_c),
      data_(std::move(data)),
      indices_(std::move(indices)),
      indptr_(std::move(indptr)) {}

std::shared_ptr<BSRMatrix> BSRMatrix::create(int64_t rows, int64_t cols,
                                             int64_t block_r, int64_t block_c,
                                             std::shared_ptr<NDArray> data,
                                             std::shared_ptr<NDArray> indices,
                                             std::shared_ptr<NDArray> indptr) {
    return std::make_shared<BSRMatrix>(rows, cols, block_r, block_c,
                                       std::move(data), std::move(indices), std::move(indptr));
}

int64_t BSRMatrix::num_blocks() const noexcept {
    return indices_ ? static_cast<int64_t>(indices_->size()) : 0;
}

DataType BSRMatrix::dtype() const noexcept {
    return data_ ? data_->dtype() : DataType::Float64;
}

std::shared_ptr<NDArray> BSRMatrix::to_dense() const {
    auto dense = NDArray::zeros({rows_, cols_}, dtype(), DeviceType::CPU);
    int64_t num_block_rows = rows_ / block_r_;
    const int64_t* b_ind = indptr_->data<int64_t>();
    const int64_t* b_idx = indices_->data<int64_t>();

    if (dtype() == DataType::Float32) {
        float* d = dense->data<float>();
        const float* b_data = data_->data<float>();
        for (int64_t bi = 0; bi < num_block_rows; ++bi) {
            for (int64_t k = b_ind[bi]; k < b_ind[bi + 1]; ++k) {
                int64_t bj = b_idx[k];
                const float* block = b_data + k * (block_r_ * block_c_);
                for (int64_t r = 0; r < block_r_; ++r) {
                    for (int64_t c = 0; c < block_c_; ++c) {
                        d[(bi * block_r_ + r) * cols_ + (bj * block_c_ + c)] = block[r * block_c_ + c];
                    }
                }
            }
        }
    } else {
        double* d = dense->data<double>();
        const double* b_data = data_->data<double>();
        for (int64_t bi = 0; bi < num_block_rows; ++bi) {
            for (int64_t k = b_ind[bi]; k < b_ind[bi + 1]; ++k) {
                int64_t bj = b_idx[k];
                const double* block = b_data + k * (block_r_ * block_c_);
                for (int64_t r = 0; r < block_r_; ++r) {
                    for (int64_t c = 0; c < block_c_; ++c) {
                        d[(bi * block_r_ + r) * cols_ + (bj * block_c_ + c)] = block[r * block_c_ + c];
                    }
                }
            }
        }
    }
    return dense;
}

std::shared_ptr<CSRMatrix> BSRMatrix::to_csr() const {
    return CSRMatrix::from_dense(*to_dense());
}

} // namespace sparse
} // namespace openkl
