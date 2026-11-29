#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/buffer.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include "openkl/compute/ndarray.hpp"
#include "openkl/bridge/tabular_tensor_bridge.hpp"
#include <memory>
#include <string>
#include <vector>
#include <unordered_map>
#include <stdexcept>

namespace openkl {
namespace sql {

enum class TensorTableLayout {
    Auto,        // Automatically pick Wide for 1D/2D, Coordinate for 3D+
    Wide,        // 2D: row_idx, col_0, col_1, ..., col_{N-1}
    Coordinate,  // N-D: dim_0, dim_1, ..., dim_{k-1}, val
};

/**
 * TensorVirtualTable wraps an N-D tensor (NDArray) and presents it as a
 * structured relational table without data copying.
 */
class TensorVirtualTable {
public:
    TensorVirtualTable(std::shared_ptr<NDArray> tensor,
                       std::string name = "tensor",
                       TensorTableLayout layout = TensorTableLayout::Auto);

    ~TensorVirtualTable() = default;

    const std::string& name() const noexcept { return name_; }
    std::shared_ptr<NDArray> tensor() const noexcept { return tensor_; }
    TensorTableLayout layout() const noexcept { return layout_; }

    size_t num_rows() const;
    size_t num_columns() const;
    std::vector<std::string> column_names() const;
    std::vector<DataType> column_types() const;

    // Convert directly to an OpenKL Table representation
    std::shared_ptr<Table> to_table() const;

    // Extract hyperplane slice
    std::shared_ptr<TensorVirtualTable> slice_hyperplane(int64_t axis, int64_t start, int64_t stop) const;

    // Fast-path vectorized dot product between two 1D/2D tensor virtual tables
    // Equivalent to SQL: SELECT SUM(A.col_k * B.col_k)
    static double compute_vectorized_dot(const NDArray& a, const NDArray& b);

    // Fast-path vectorized hyperplane sum: SELECT SUM(col_j) FROM tensor WHERE row_idx BETWEEN start AND stop
    static double compute_hyperplane_sum(const NDArray& tensor, int64_t col_idx = -1, int64_t row_start = 0, int64_t row_stop = -1);

private:
    std::shared_ptr<NDArray> tensor_;
    std::string name_;
    TensorTableLayout layout_;
    mutable std::shared_ptr<Table> cached_table_;
};

} // namespace sql
} // namespace openkl
