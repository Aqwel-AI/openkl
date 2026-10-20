#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/buffer.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include "openkl/compute/ndarray.hpp"
#include <memory>
#include <vector>
#include <string>
#include <stdexcept>

namespace openkl {
namespace bridge {

/**
 * Result structure returned when creating an NDArray view from a Table.
 */
struct TensorViewResult {
    std::shared_ptr<NDArray> tensor;
    bool is_zero_copy = false;
    std::string layout; // "column_major" (Fortran), "row_major" (C-contiguous), "strided", or "copied"
    size_t rows = 0;
    size_t cols = 0;
};

/**
 * Checks whether the given Table (or subset of column names) can produce
 * a 100% zero-copy 2D NDArray view without memory allocation.
 *
 * Requirements for zero-copy 2D view:
 * 1. All selected columns must have identical DataType and DeviceType.
 * 2. No selected column can have a null bitmap.
 * 3. Column data pointers must be uniformly spaced with constant column stride
 *    (e.g., column-major Fortran contiguous layout where col[j+1] - col[j] == rows * itemsize).
 */
bool can_zero_copy_tensor_view(
    const std::shared_ptr<Table>& table,
    const std::vector<std::string>& column_names = {}
);

/**
 * Converts a Table (or subset of column names) into an NDArray tensor view.
 *
 * If columns satisfy zero-copy requirements:
 *   Returns an NDArray with calculated 2D strides and zero bytes copied.
 * If columns do not satisfy zero-copy requirements:
 *   - If copy_if_needed == false: throws std::invalid_argument explaining the mismatch.
 *   - If copy_if_needed == true: copies and packs data into an optimal 64-byte aligned NDArray.
 */
TensorViewResult table_to_tensor_view(
    const std::shared_ptr<Table>& table,
    const std::vector<std::string>& column_names = {},
    bool copy_if_needed = false,
    DeviceType target_device = DeviceType::Auto
);

/**
 * Converts a single Column into a 1D NDArray tensor view.
 * Always 100% zero-copy for numeric/vector columns.
 */
std::shared_ptr<NDArray> column_to_tensor_view(
    const std::shared_ptr<Column>& col
);

/**
 * Converts a 1D or 2D NDArray into a Table view with zero copy.
 *
 * For a 2D tensor of shape [rows, cols]:
 * - If Fortran-ordered (column-major): each column j is a 100% zero-copy Column
 *   pointing directly into the underlying buffer offset (j * rows * itemsize).
 * - If C-ordered (row-major):
 *   - If copy_if_needed == false: throws std::invalid_argument because standard columnar
 *     engines require contiguous column buffers.
 *   - If copy_if_needed == true: transposes/copies data into column-major format.
 */
std::shared_ptr<Table> tensor_to_table_view(
    const std::shared_ptr<NDArray>& tensor,
    const std::vector<std::string>& column_names = {},
    bool copy_if_needed = false
);

/**
 * Creates a Table whose columns are backed by a single contiguous 2D buffer
 * in Fortran (column-major) layout, enabling instant bidirectional zero-copy
 * mutation between Table and NDArray.
 */
std::shared_ptr<Table> create_contiguous_table(
    size_t num_rows,
    const std::vector<std::string>& column_names,
    DataType dtype = DataType::Float64,
    DeviceType device = DeviceType::CPU
);

} // namespace bridge
} // namespace openkl
