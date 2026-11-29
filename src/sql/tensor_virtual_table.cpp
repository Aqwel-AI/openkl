#include "openkl/sql/tensor_virtual_table.hpp"
#include <cmath>
#include <numeric>

namespace openkl {
namespace sql {

TensorVirtualTable::TensorVirtualTable(
    std::shared_ptr<NDArray> tensor,
    std::string name,
    TensorTableLayout layout
) : tensor_(std::move(tensor)),
    name_(std::move(name)),
    layout_(layout) {
    if (!tensor_) {
        throw std::invalid_argument("Tensor cannot be null in TensorVirtualTable");
    }
    if (layout_ == TensorTableLayout::Auto) {
        if (tensor_->ndim() <= 2) {
            layout_ = TensorTableLayout::Wide;
        } else {
            layout_ = TensorTableLayout::Coordinate;
        }
    }
}

size_t TensorVirtualTable::num_rows() const {
    if (!tensor_) return 0;
    if (layout_ == TensorTableLayout::Wide) {
        return tensor_->ndim() >= 1 ? static_cast<size_t>(tensor_->shape()[0]) : 0;
    } else {
        return tensor_->size();
    }
}

size_t TensorVirtualTable::num_columns() const {
    if (!tensor_) return 0;
    if (layout_ == TensorTableLayout::Wide) {
        if (tensor_->ndim() == 1) return 2; // row_idx, val
        return 1 + static_cast<size_t>(tensor_->shape()[1]); // row_idx, col_0, ..., col_{N-1}
    } else {
        return tensor_->ndim() + 1; // dim_0, dim_1, ..., val
    }
}

std::vector<std::string> TensorVirtualTable::column_names() const {
    std::vector<std::string> names;
    if (!tensor_) return names;

    if (layout_ == TensorTableLayout::Wide) {
        names.push_back("row_idx");
        if (tensor_->ndim() == 1) {
            names.push_back("val");
        } else {
            size_t cols = static_cast<size_t>(tensor_->shape()[1]);
            for (size_t j = 0; j < cols; ++j) {
                names.push_back("col_" + std::to_string(j));
            }
        }
    } else {
        for (size_t d = 0; d < tensor_->ndim(); ++d) {
            names.push_back("dim_" + std::to_string(d));
        }
        names.push_back("val");
    }
    return names;
}

std::vector<DataType> TensorVirtualTable::column_types() const {
    std::vector<DataType> types;
    if (!tensor_) return types;

    if (layout_ == TensorTableLayout::Wide) {
        types.push_back(DataType::Int64); // row_idx
        size_t cols = tensor_->ndim() == 1 ? 1 : static_cast<size_t>(tensor_->shape()[1]);
        for (size_t j = 0; j < cols; ++j) {
            types.push_back(tensor_->dtype());
        }
    } else {
        for (size_t d = 0; d < tensor_->ndim(); ++d) {
            types.push_back(DataType::Int64); // dim coordinates
        }
        types.push_back(tensor_->dtype()); // val
    }
    return types;
}

std::shared_ptr<Table> TensorVirtualTable::to_table() const {
    if (cached_table_) return cached_table_;
    if (!tensor_) return Table::create({});

    size_t rows = num_rows();
    std::vector<std::shared_ptr<Column>> columns;

    if (layout_ == TensorTableLayout::Wide) {
        // 1. row_idx column
        auto row_idx_buf = Buffer::create(rows * sizeof(int64_t), tensor_->device());
        int64_t* row_indices = row_idx_buf->as<int64_t>();
        for (size_t i = 0; i < rows; ++i) row_indices[i] = static_cast<int64_t>(i);
        columns.push_back(std::make_shared<Column>(DataType::Int64, rows, row_idx_buf, nullptr, "row_idx"));

        if (tensor_->ndim() == 1) {
            // 1D tensor: zero-copy column view
            auto col_buf = Buffer::from_unowned(
                tensor_->raw_data(), tensor_->nbytes(), tensor_->device(),
                [t = tensor_]() {}
            );
            columns.push_back(std::make_shared<Column>(tensor_->dtype(), rows, col_buf, nullptr, "val"));
        } else {
            // 2D tensor: use bridge for zero-copy slicing
            auto f_tensor = tensor_->is_f_contiguous() ? tensor_ : tensor_->asfortranarray();
            size_t cols = static_cast<size_t>(f_tensor->shape()[1]);
            size_t itemsize = data_type_size(f_tensor->dtype());

            for (size_t j = 0; j < cols; ++j) {
                char* col_data = static_cast<char*>(f_tensor->raw_data()) + j * rows * itemsize;
                auto col_buf = Buffer::from_unowned(
                    col_data, rows * itemsize, f_tensor->device(),
                    [f_tensor]() {}
                );
                std::string col_name = "col_" + std::to_string(j);
                columns.push_back(std::make_shared<Column>(f_tensor->dtype(), rows, col_buf, nullptr, col_name));
            }
        }
    } else {
        // Coordinate layout for N-D tensors
        size_t total_elements = tensor_->size();
        size_t ndim = tensor_->ndim();
        const auto& shape = tensor_->shape();

        // Coordinate buffers
        std::vector<std::shared_ptr<Buffer>> dim_bufs;
        for (size_t d = 0; d < ndim; ++d) {
            auto buf = Buffer::create(total_elements * sizeof(int64_t), tensor_->device());
            dim_bufs.push_back(buf);
        }

        // Fill coordinate values
        std::vector<int64_t> current_coords(ndim, 0);
        for (size_t i = 0; i < total_elements; ++i) {
            // Compute multi-index for current linear index i
            int64_t rem = static_cast<int64_t>(i);
            for (int d = static_cast<int>(ndim) - 1; d >= 0; --d) {
                current_coords[d] = rem % shape[d];
                rem /= shape[d];
            }
            for (size_t d = 0; d < ndim; ++d) {
                dim_bufs[d]->as<int64_t>()[i] = current_coords[d];
            }
        }

        for (size_t d = 0; d < ndim; ++d) {
            columns.push_back(std::make_shared<Column>(
                DataType::Int64, total_elements, dim_bufs[d], nullptr, "dim_" + std::to_string(d)
            ));
        }

        // val column (flattened copy or contiguous reference)
        auto c_tensor = tensor_->is_c_contiguous() ? tensor_ : tensor_->ascontiguousarray();
        auto val_buf = Buffer::from_unowned(
            c_tensor->raw_data(), c_tensor->nbytes(), c_tensor->device(),
            [c_tensor]() {}
        );
        columns.push_back(std::make_shared<Column>(c_tensor->dtype(), total_elements, val_buf, nullptr, "val"));
    }

    cached_table_ = Table::create(columns);
    return cached_table_;
}

std::shared_ptr<TensorVirtualTable> TensorVirtualTable::slice_hyperplane(
    int64_t axis, int64_t start, int64_t stop
) const {
    if (!tensor_) return nullptr;
    // Build slice range
    std::vector<Slice> slices;
    for (size_t i = 0; i < tensor_->ndim(); ++i) {
        if (static_cast<int64_t>(i) == axis) {
            slices.emplace_back(start, stop, 1, false);
        } else {
            slices.emplace_back(0, tensor_->shape()[i], 1, false);
        }
    }
    auto sliced_tensor = tensor_->slice(slices);
    return std::make_shared<TensorVirtualTable>(sliced_tensor, name_ + "_slice", layout_);
}

static double extract_scalar(const NDArray& arr) {
    if (arr.size() == 0 || !arr.raw_data()) return 0.0;
    switch (arr.dtype()) {
        case DataType::Float64: return arr.data<double>()[0];
        case DataType::Float32: return static_cast<double>(arr.data<float>()[0]);
        case DataType::Int64:   return static_cast<double>(arr.data<int64_t>()[0]);
        case DataType::Int32:   return static_cast<double>(arr.data<int32_t>()[0]);
        default:                return 0.0;
    }
}

double TensorVirtualTable::compute_vectorized_dot(const NDArray& a, const NDArray& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("Tensors must have equal size for vectorized dot product");
    }
    auto a_flat = a.is_c_contiguous() ? a.shared_from_this() : a.ascontiguousarray();
    auto b_flat = b.is_c_contiguous() ? b.shared_from_this() : b.ascontiguousarray();

    size_t n = a.size();
    double acc = 0.0;

    if (a.dtype() == DataType::Float64 && b.dtype() == DataType::Float64) {
        const double* pa = a_flat->data<double>();
        const double* pb = b_flat->data<double>();
        for (size_t i = 0; i < n; ++i) acc += pa[i] * pb[i];
    } else if (a.dtype() == DataType::Float32 && b.dtype() == DataType::Float32) {
        const float* pa = a_flat->data<float>();
        const float* pb = b_flat->data<float>();
        for (size_t i = 0; i < n; ++i) acc += static_cast<double>(pa[i] * pb[i]);
    } else {
        auto mul = a.multiply(b);
        auto s = mul->sum();
        acc = extract_scalar(*s);
    }
    return acc;
}

double TensorVirtualTable::compute_hyperplane_sum(
    const NDArray& tensor, int64_t col_idx, int64_t row_start, int64_t row_stop
) {
    if (tensor.ndim() == 1) {
        size_t n = tensor.size();
        size_t st = row_start < 0 ? 0 : static_cast<size_t>(row_start);
        size_t sp = (row_stop < 0 || row_stop > static_cast<int64_t>(n)) ? n : static_cast<size_t>(row_stop);
        double acc = 0.0;
        if (tensor.dtype() == DataType::Float64) {
            const double* p = tensor.data<double>();
            for (size_t i = st; i < sp; ++i) acc += p[i];
        } else if (tensor.dtype() == DataType::Float32) {
            const float* p = tensor.data<float>();
            for (size_t i = st; i < sp; ++i) acc += static_cast<double>(p[i]);
        }
        return acc;
    }

    if (tensor.ndim() == 2) {
        size_t rows = static_cast<size_t>(tensor.shape()[0]);
        size_t cols = static_cast<size_t>(tensor.shape()[1]);
        size_t st = row_start < 0 ? 0 : static_cast<size_t>(row_start);
        size_t sp = (row_stop < 0 || row_stop > static_cast<int64_t>(rows)) ? rows : static_cast<size_t>(row_stop);

        if (col_idx >= 0 && col_idx < static_cast<int64_t>(cols)) {
            double acc = 0.0;
            for (size_t i = st; i < sp; ++i) {
                size_t offset = tensor.is_f_contiguous() ? (i + col_idx * rows) : (i * cols + col_idx);
                if (tensor.dtype() == DataType::Float64) {
                    acc += tensor.data<double>()[offset];
                } else if (tensor.dtype() == DataType::Float32) {
                    acc += static_cast<double>(tensor.data<float>()[offset]);
                }
            }
            return acc;
        } else {
            auto sum_arr = tensor.sum();
            return extract_scalar(*sum_arr);
        }
    }
    return 0.0;
}

} // namespace sql
} // namespace openkl
