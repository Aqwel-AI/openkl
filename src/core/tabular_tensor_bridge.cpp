#include "openkl/bridge/tabular_tensor_bridge.hpp"
#include <cstring>
#include <sstream>

namespace openkl {
namespace bridge {

bool can_zero_copy_tensor_view(
    const std::shared_ptr<Table>& table,
    const std::vector<std::string>& column_names
) {
    if (!table) return false;
    size_t num_rows = table->num_rows();
    if (num_rows == 0) return true;

    std::vector<std::shared_ptr<Column>> cols;
    if (column_names.empty()) {
        cols = table->columns();
    } else {
        cols.reserve(column_names.size());
        for (const auto& name : column_names) {
            auto c = table->get_column(name);
            if (!c) return false;
            cols.push_back(c);
        }
    }

    if (cols.empty()) return true;
    if (cols.size() == 1) {
        const auto& c = cols[0];
        return (c && c->buffer() && !c->has_nulls() &&
                c->type() != DataType::String && c->type() != DataType::Categorical);
    }

    auto col0 = cols[0];
    if (!col0 || !col0->buffer() || col0->has_nulls()) return false;
    if (col0->type() == DataType::String || col0->type() == DataType::Categorical) return false;

    DataType expected_type = col0->type();
    DeviceType expected_dev = col0->device();
    size_t itemsize = data_type_size(expected_type);
    size_t expected_stride = num_rows * itemsize;

    uintptr_t prev_ptr = reinterpret_cast<uintptr_t>(col0->data<void>());

    for (size_t i = 1; i < cols.size(); ++i) {
        const auto& c = cols[i];
        if (!c || !c->buffer() || c->has_nulls()) return false;
        if (c->type() != expected_type || c->device() != expected_dev) return false;

        uintptr_t curr_ptr = reinterpret_cast<uintptr_t>(c->data<void>());
        if (curr_ptr - prev_ptr != expected_stride) {
            return false;
        }
        prev_ptr = curr_ptr;
    }

    return true;
}

TensorViewResult table_to_tensor_view(
    const std::shared_ptr<Table>& table,
    const std::vector<std::string>& column_names,
    bool copy_if_needed,
    DeviceType target_device
) {
    if (!table) {
        throw std::invalid_argument("Table cannot be null");
    }

    size_t num_rows = table->num_rows();
    std::vector<std::shared_ptr<Column>> cols;
    if (column_names.empty()) {
        cols = table->columns();
    } else {
        cols.reserve(column_names.size());
        for (const auto& name : column_names) {
            auto c = table->get_column(name);
            if (!c) {
                throw std::invalid_argument("Column '" + name + "' not found in Table");
            }
            cols.push_back(c);
        }
    }

    size_t num_cols = cols.size();
    TensorViewResult res;
    res.rows = num_rows;
    res.cols = num_cols;

    if (num_cols == 0 || num_rows == 0) {
        res.tensor = NDArray::zeros({static_cast<int64_t>(num_rows), static_cast<int64_t>(num_cols)},
                                    DataType::Float64,
                                    target_device == DeviceType::Auto ? DeviceType::CPU : target_device);
        res.is_zero_copy = true;
        res.layout = "empty";
        return res;
    }

    // Check zero-copy possibility
    if (can_zero_copy_tensor_view(table, column_names)) {
        auto col0 = cols[0];
        DataType dtype = col0->type();
        DeviceType dev = col0->device();
        size_t itemsize = data_type_size(dtype);
        size_t total_bytes = num_rows * num_cols * itemsize;

        // Create unowned buffer pointing to col0's memory, capturing table to maintain lifetime
        auto unowned_buf = Buffer::from_unowned(
            col0->data<void>(),
            total_bytes,
            dev,
            [table]() { /* keep table and its columns alive */ }
        );

        // Fortran layout: row stride is itemsize, column stride is num_rows * itemsize
        std::vector<int64_t> shape = {static_cast<int64_t>(num_rows), static_cast<int64_t>(num_cols)};
        std::vector<int64_t> strides = {
            static_cast<int64_t>(itemsize),
            static_cast<int64_t>(num_rows * itemsize)
        };

        res.tensor = NDArray::from_buffer(unowned_buf, shape, strides, 0, dtype);
        res.is_zero_copy = true;
        res.layout = "column_major";
        return res;
    }

    if (!copy_if_needed) {
        std::ostringstream oss;
        oss << "Cannot create zero-copy 2D tensor view from Table (" << num_rows << " rows, "
            << num_cols << " cols): columns are either non-contiguous in memory, have differing dtypes, "
            << "contain nulls, or are non-numeric. Set copy=True to allow copying, or create a contiguous "
            << "Table via create_contiguous_table().";
        throw std::invalid_argument(oss.str());
    }

    // Fallback: Copy and pack into optimal contiguous NDArray
    DataType common_dtype = cols[0]->type();
    DeviceType dev = (target_device == DeviceType::Auto) ? cols[0]->device() : target_device;
    if (common_dtype == DataType::String || common_dtype == DataType::Categorical) {
        common_dtype = DataType::Float64;
    }

    // Create 2D NDArray (C-contiguous or Fortran)
    std::vector<int64_t> shape = {static_cast<int64_t>(num_rows), static_cast<int64_t>(num_cols)};
    auto dst_tensor = NDArray::create(shape, common_dtype, dev, /*fortran_order=*/true);
    size_t itemsize = data_type_size(common_dtype);

    for (size_t j = 0; j < num_cols; ++j) {
        const auto& col = cols[j];
        char* dst_col_ptr = static_cast<char*>(dst_tensor->raw_data()) + j * num_rows * itemsize;

        if (col->type() == common_dtype && col->data<void>()) {
            std::memcpy(dst_col_ptr, col->data<void>(), num_rows * itemsize);
        } else {
            // Type conversion element-by-element
            for (size_t i = 0; i < num_rows; ++i) {
                double val = 0.0;
                switch (col->type()) {
                    case DataType::Float32: val = col->data<float>()[i]; break;
                    case DataType::Float64: val = col->data<double>()[i]; break;
                    case DataType::Int32: val = col->data<int32_t>()[i]; break;
                    case DataType::Int64: val = col->data<int64_t>()[i]; break;
                    case DataType::Int16: val = col->data<int16_t>()[i]; break;
                    case DataType::Int8: val = col->data<int8_t>()[i]; break;
                    case DataType::UInt32: val = col->data<uint32_t>()[i]; break;
                    case DataType::UInt64: val = col->data<uint64_t>()[i]; break;
                    case DataType::Bool: val = col->data<uint8_t>()[i] ? 1.0 : 0.0; break;
                    default: val = 0.0; break;
                }
                if (common_dtype == DataType::Float64) {
                    reinterpret_cast<double*>(dst_col_ptr)[i] = val;
                } else if (common_dtype == DataType::Float32) {
                    reinterpret_cast<float*>(dst_col_ptr)[i] = static_cast<float>(val);
                } else if (common_dtype == DataType::Int64) {
                    reinterpret_cast<int64_t*>(dst_col_ptr)[i] = static_cast<int64_t>(val);
                } else if (common_dtype == DataType::Int32) {
                    reinterpret_cast<int32_t*>(dst_col_ptr)[i] = static_cast<int32_t>(val);
                }
            }
        }
    }

    res.tensor = dst_tensor;
    res.is_zero_copy = false;
    res.layout = "copied";
    return res;
}

std::shared_ptr<NDArray> column_to_tensor_view(
    const std::shared_ptr<Column>& col
) {
    if (!col) {
        throw std::invalid_argument("Column cannot be null");
    }
    if (!col->buffer() || !col->data<void>()) {
        throw std::invalid_argument("Column has no allocated buffer");
    }
    if (col->type() == DataType::String || col->type() == DataType::Categorical) {
        throw std::invalid_argument("Cannot create numeric tensor view from String/Categorical column");
    }

    size_t length = col->size();
    DataType dtype = col->type();
    size_t itemsize = data_type_size(dtype);
    size_t total_bytes = length * itemsize;

    auto unowned_buf = Buffer::from_unowned(
        col->data<void>(),
        total_bytes,
        col->device(),
        [col]() { /* keep column alive */ }
    );

    std::vector<int64_t> shape = {static_cast<int64_t>(length)};
    std::vector<int64_t> strides = {static_cast<int64_t>(itemsize)};

    return NDArray::from_buffer(unowned_buf, shape, strides, 0, dtype);
}

std::shared_ptr<Table> tensor_to_table_view(
    const std::shared_ptr<NDArray>& tensor,
    const std::vector<std::string>& column_names,
    bool copy_if_needed
) {
    if (!tensor) {
        throw std::invalid_argument("Tensor cannot be null");
    }

    if (tensor->ndim() == 1) {
        size_t length = tensor->shape()[0];
        std::string col_name = column_names.empty() ? "col_0" : column_names[0];
        size_t total_bytes = tensor->nbytes();

        auto unowned_buf = Buffer::from_unowned(
            tensor->raw_data(),
            total_bytes,
            tensor->device(),
            [tensor]() { /* keep tensor alive */ }
        );

        auto col = std::make_shared<Column>(tensor->dtype(), length, unowned_buf, nullptr, col_name);
        return Table::create({col});
    }

    if (tensor->ndim() != 2) {
        throw std::invalid_argument("Only 1D and 2D tensors can be converted to a Table view");
    }

    size_t rows = static_cast<size_t>(tensor->shape()[0]);
    size_t cols = static_cast<size_t>(tensor->shape()[1]);
    DataType dtype = tensor->dtype();
    size_t itemsize = data_type_size(dtype);

    std::shared_ptr<NDArray> target_tensor = tensor;

    if (!tensor->is_f_contiguous()) {
        if (!copy_if_needed) {
            throw std::invalid_argument(
                "NDArray is not Fortran-contiguous (column-major). Standard columnar tables require "
                "contiguous memory for each column. Set copy=True to allow layout conversion, or transpose/order first."
            );
        }
        target_tensor = tensor->asfortranarray();
    }

    std::vector<std::shared_ptr<Column>> columns;
    columns.reserve(cols);

    for (size_t j = 0; j < cols; ++j) {
        std::string col_name = (j < column_names.size()) ? column_names[j] : ("col_" + std::to_string(j));
        size_t offset_bytes = j * rows * itemsize;
        char* col_ptr = static_cast<char*>(target_tensor->raw_data()) + offset_bytes;

        auto col_buf = Buffer::from_unowned(
            col_ptr,
            rows * itemsize,
            target_tensor->device(),
            [target_tensor]() { /* keep target_tensor alive */ }
        );

        auto col = std::make_shared<Column>(dtype, rows, col_buf, nullptr, col_name);
        columns.push_back(col);
    }

    return Table::create(columns);
}

std::shared_ptr<Table> create_contiguous_table(
    size_t num_rows,
    const std::vector<std::string>& column_names,
    DataType dtype,
    DeviceType device
) {
    size_t num_cols = column_names.size();
    if (num_cols == 0) {
        return Table::create({});
    }

    size_t itemsize = data_type_size(dtype);
    size_t col_bytes = num_rows * itemsize;
    size_t total_bytes = num_cols * col_bytes;

    auto master_buffer = Buffer::create(total_bytes, device);

    std::vector<std::shared_ptr<Column>> columns;
    columns.reserve(num_cols);

    for (size_t j = 0; j < num_cols; ++j) {
        size_t offset = j * col_bytes;
        char* col_data = static_cast<char*>(master_buffer->data()) + offset;

        auto col_buf = Buffer::from_unowned(
            col_data,
            col_bytes,
            device,
            [master_buffer]() { /* keep master_buffer alive */ }
        );

        auto col = std::make_shared<Column>(dtype, num_rows, col_buf, nullptr, column_names[j]);
        columns.push_back(col);
    }

    return Table::create(columns);
}

} // namespace bridge
} // namespace openkl
