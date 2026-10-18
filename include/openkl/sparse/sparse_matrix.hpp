#pragma once

#include "openkl/compute/ndarray.hpp"
#include <vector>
#include <memory>
#include <utility>
#include <string>
#include <cstdint>

namespace openkl {
namespace sparse {

class COOMatrix;
class CSCMatrix;
class BSRMatrix;

// ============================================================================
// Phase 236: Compressed Sparse Row Matrix (CSRMatrix)
// ============================================================================
class CSRMatrix : public std::enable_shared_from_this<CSRMatrix> {
public:
    CSRMatrix(int64_t rows, int64_t cols,
              std::shared_ptr<NDArray> values,
              std::shared_ptr<NDArray> indices,
              std::shared_ptr<NDArray> indptr);

    static std::shared_ptr<CSRMatrix> create(int64_t rows, int64_t cols,
                                             std::shared_ptr<NDArray> values,
                                             std::shared_ptr<NDArray> indices,
                                             std::shared_ptr<NDArray> indptr);

    static std::shared_ptr<CSRMatrix> from_dense(const NDArray& dense, double atol = 1e-9);
    static std::shared_ptr<CSRMatrix> eye(int64_t n, DataType dtype = DataType::Float64);
    static std::shared_ptr<CSRMatrix> diags(const NDArray& diag_vals, int64_t offset = 0);

    int64_t rows() const noexcept { return rows_; }
    int64_t cols() const noexcept { return cols_; }
    int64_t nnz() const noexcept;
    std::pair<int64_t, int64_t> shape() const noexcept { return {rows_, cols_}; }
    DataType dtype() const noexcept;

    std::shared_ptr<NDArray> values() const noexcept { return values_; }
    std::shared_ptr<NDArray> indices() const noexcept { return indices_; }
    std::shared_ptr<NDArray> indptr() const noexcept { return indptr_; }

    std::shared_ptr<NDArray> to_dense() const;
    std::shared_ptr<COOMatrix> to_coo() const;
    std::shared_ptr<CSCMatrix> to_csc() const;
    std::shared_ptr<BSRMatrix> to_bsr(int64_t block_r, int64_t block_c) const;

    std::shared_ptr<CSRMatrix> transpose() const;
    std::shared_ptr<CSRMatrix> scale(double alpha) const;
    std::shared_ptr<CSRMatrix> add(const CSRMatrix& other, double alpha = 1.0, double beta = 1.0) const;
    std::shared_ptr<CSRMatrix> slice_rows(int64_t start_row, int64_t end_row) const;

private:
    int64_t rows_{0};
    int64_t cols_{0};
    std::shared_ptr<NDArray> values_;
    std::shared_ptr<NDArray> indices_;
    std::shared_ptr<NDArray> indptr_;
};

// ============================================================================
// Phase 236: Compressed Sparse Column Matrix (CSCMatrix)
// ============================================================================
class CSCMatrix : public std::enable_shared_from_this<CSCMatrix> {
public:
    CSCMatrix(int64_t rows, int64_t cols,
              std::shared_ptr<NDArray> values,
              std::shared_ptr<NDArray> indices,
              std::shared_ptr<NDArray> indptr);

    static std::shared_ptr<CSCMatrix> create(int64_t rows, int64_t cols,
                                             std::shared_ptr<NDArray> values,
                                             std::shared_ptr<NDArray> indices,
                                             std::shared_ptr<NDArray> indptr);

    static std::shared_ptr<CSCMatrix> from_dense(const NDArray& dense, double atol = 1e-9);

    int64_t rows() const noexcept { return rows_; }
    int64_t cols() const noexcept { return cols_; }
    int64_t nnz() const noexcept;
    std::pair<int64_t, int64_t> shape() const noexcept { return {rows_, cols_}; }
    DataType dtype() const noexcept;

    std::shared_ptr<NDArray> values() const noexcept { return values_; }
    std::shared_ptr<NDArray> indices() const noexcept { return indices_; }
    std::shared_ptr<NDArray> indptr() const noexcept { return indptr_; }

    std::shared_ptr<NDArray> to_dense() const;
    std::shared_ptr<CSRMatrix> to_csr() const;
    std::shared_ptr<COOMatrix> to_coo() const;

private:
    int64_t rows_{0};
    int64_t cols_{0};
    std::shared_ptr<NDArray> values_;
    std::shared_ptr<NDArray> indices_;
    std::shared_ptr<NDArray> indptr_;
};

// ============================================================================
// Phase 236: Coordinate Format Matrix (COOMatrix)
// ============================================================================
class COOMatrix : public std::enable_shared_from_this<COOMatrix> {
public:
    COOMatrix(int64_t rows, int64_t cols,
              std::shared_ptr<NDArray> data,
              std::shared_ptr<NDArray> row,
              std::shared_ptr<NDArray> col);

    static std::shared_ptr<COOMatrix> create(int64_t rows, int64_t cols,
                                             std::shared_ptr<NDArray> data,
                                             std::shared_ptr<NDArray> row,
                                             std::shared_ptr<NDArray> col);

    static std::shared_ptr<COOMatrix> from_dense(const NDArray& dense, double atol = 1e-9);

    int64_t rows() const noexcept { return rows_; }
    int64_t cols() const noexcept { return cols_; }
    int64_t nnz() const noexcept;
    std::pair<int64_t, int64_t> shape() const noexcept { return {rows_, cols_}; }
    DataType dtype() const noexcept;

    std::shared_ptr<NDArray> data() const noexcept { return data_; }
    std::shared_ptr<NDArray> row() const noexcept { return row_; }
    std::shared_ptr<NDArray> col() const noexcept { return col_; }

    std::shared_ptr<NDArray> to_dense() const;
    std::shared_ptr<CSRMatrix> to_csr() const;
    std::shared_ptr<CSCMatrix> to_csc() const;

private:
    int64_t rows_{0};
    int64_t cols_{0};
    std::shared_ptr<NDArray> data_;
    std::shared_ptr<NDArray> row_;
    std::shared_ptr<NDArray> col_;
};

// ============================================================================
// Phase 236: Block Sparse Row Matrix (BSRMatrix)
// ============================================================================
class BSRMatrix : public std::enable_shared_from_this<BSRMatrix> {
public:
    BSRMatrix(int64_t rows, int64_t cols,
              int64_t block_r, int64_t block_c,
              std::shared_ptr<NDArray> data,
              std::shared_ptr<NDArray> indices,
              std::shared_ptr<NDArray> indptr);

    static std::shared_ptr<BSRMatrix> create(int64_t rows, int64_t cols,
                                             int64_t block_r, int64_t block_c,
                                             std::shared_ptr<NDArray> data,
                                             std::shared_ptr<NDArray> indices,
                                             std::shared_ptr<NDArray> indptr);

    int64_t rows() const noexcept { return rows_; }
    int64_t cols() const noexcept { return cols_; }
    int64_t block_r() const noexcept { return block_r_; }
    int64_t block_c() const noexcept { return block_c_; }
    int64_t num_blocks() const noexcept;
    std::pair<int64_t, int64_t> shape() const noexcept { return {rows_, cols_}; }
    std::pair<int64_t, int64_t> block_size() const noexcept { return {block_r_, block_c_}; }
    DataType dtype() const noexcept;

    std::shared_ptr<NDArray> data() const noexcept { return data_; }
    std::shared_ptr<NDArray> indices() const noexcept { return indices_; }
    std::shared_ptr<NDArray> indptr() const noexcept { return indptr_; }

    std::shared_ptr<NDArray> to_dense() const;
    std::shared_ptr<CSRMatrix> to_csr() const;

private:
    int64_t rows_{0};
    int64_t cols_{0};
    int64_t block_r_{1};
    int64_t block_c_{1};
    std::shared_ptr<NDArray> data_;
    std::shared_ptr<NDArray> indices_;
    std::shared_ptr<NDArray> indptr_;
};

} // namespace sparse
} // namespace openkl
