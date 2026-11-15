#include "openkl/core/nulls.hpp"
#include <cstring>
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <limits>

namespace openkl {
namespace nulls {

std::shared_ptr<Buffer> create_null_bitmap(size_t length, bool all_valid, DeviceType device) {
    size_t num_bytes = (length + 7) / 8;
    if (num_bytes == 0) num_bytes = 1;
    auto buf = Buffer::create(num_bytes, device);
    uint8_t init_val = all_valid ? 0xFF : 0x00;
    std::memset(buf->data(), init_val, num_bytes);
    return buf;
}

void set_null_bit(uint8_t* bitmap, size_t index, bool is_valid) {
    if (!bitmap) return;
    size_t byte_idx = index >> 3;
    uint8_t bit_mask = static_cast<uint8_t>(1 << (index & 7));
    if (is_valid) {
        bitmap[byte_idx] |= bit_mask;
    } else {
        bitmap[byte_idx] &= ~bit_mask;
    }
}

bool get_null_bit(const uint8_t* bitmap, size_t index) {
    if (!bitmap) return true;
    size_t byte_idx = index >> 3;
    uint8_t bit_mask = static_cast<uint8_t>(1 << (index & 7));
    return (bitmap[byte_idx] & bit_mask) != 0;
}

bool is_null(const Column& col, size_t index) {
    if (index >= col.size()) return false;

    if (col.null_bitmap()) {
        const uint8_t* bm = col.null_bitmap()->as<uint8_t>();
        if (!get_null_bit(bm, index)) {
            return true;
        }
    }

    if (col.type() == DataType::Float16) {
        const uint16_t* d = col.data<uint16_t>();
        if (d && (d[index] & 0x7c00u) == 0x7c00u && (d[index] & 0x03ffu)) return true;
    } else if (col.type() == DataType::Float32) {
        const float* d = col.data<float>();
        if (d && std::isnan(d[index])) return true;
    } else if (col.type() == DataType::Float64) {
        const double* d = col.data<double>();
        if (d && std::isnan(d[index])) return true;
    }

    return false;
}

std::shared_ptr<Column> is_null(const Column& col) {
    size_t len = col.size();
    auto res = Column::create(DataType::UInt8, len, DeviceType::CPU, col.name() + "_is_null");
    uint8_t* out = res->data<uint8_t>();

    for (size_t i = 0; i < len; ++i) {
        out[i] = is_null(col, i) ? 1 : 0;
    }
    return res;
}

std::shared_ptr<Column> is_not_null(const Column& col) {
    size_t len = col.size();
    auto res = Column::create(DataType::UInt8, len, DeviceType::CPU, col.name() + "_is_not_null");
    uint8_t* out = res->data<uint8_t>();

    for (size_t i = 0; i < len; ++i) {
        out[i] = is_null(col, i) ? 0 : 1;
    }
    return res;
}

namespace {

template <typename T>
size_t count_float_nulls(const T* d, const uint8_t* bm, size_t len) {
    size_t count = 0;
    if (!d) return 0;
    if (bm) {
        for (size_t i = 0; i < len; ++i) {
            count += (!get_null_bit(bm, i) || std::isnan(d[i])) ? 1 : 0;
        }
    } else {
        for (size_t i = 0; i < len; ++i) {
            count += std::isnan(d[i]) ? 1 : 0;
        }
    }
    return count;
}

}  // namespace

size_t null_count(const Column& col) {
    // Same definition as is_null(): an unset validity bit, or a NaN float.
    const size_t len = col.size();
    const uint8_t* bm = col.null_bitmap() ? col.null_bitmap()->as<uint8_t>() : nullptr;
    switch (col.type()) {
        case DataType::Float32:
            return count_float_nulls(col.data<float>(), bm, len);
        case DataType::Float64:
            return count_float_nulls(col.data<double>(), bm, len);
        case DataType::Float16: {
            size_t count = 0;
            for (size_t i = 0; i < len; ++i) {
                if (is_null(col, i)) count++;
            }
            return count;
        }
        default:
            break;
    }
    if (!bm) return 0;
    size_t valid = 0;
    const size_t full_bytes = len / 8;
    for (size_t b = 0; b < full_bytes; ++b) {
        valid += static_cast<size_t>(__builtin_popcount(bm[b]));
    }
    for (size_t i = full_bytes * 8; i < len; ++i) {
        valid += get_null_bit(bm, i) ? 1 : 0;
    }
    return len - valid;
}

std::shared_ptr<Column> fill_null_scalar(const Column& col, double value) {
    size_t len = col.size();
    auto res = Column::create(col.type(), len, col.device(), col.name());

    switch (col.type()) {
        case DataType::Float32: {
            const float* src = col.data<float>();
            float* dst = res->data<float>();
            float fill_val = static_cast<float>(value);
            for (size_t i = 0; i < len; ++i) {
                dst[i] = is_null(col, i) ? fill_val : src[i];
            }
            break;
        }
        case DataType::Float64: {
            const double* src = col.data<double>();
            double* dst = res->data<double>();
            for (size_t i = 0; i < len; ++i) {
                dst[i] = is_null(col, i) ? value : src[i];
            }
            break;
        }
        case DataType::Int32: {
            const int32_t* src = col.data<int32_t>();
            int32_t* dst = res->data<int32_t>();
            int32_t fill_val = static_cast<int32_t>(value);
            for (size_t i = 0; i < len; ++i) {
                dst[i] = is_null(col, i) ? fill_val : src[i];
            }
            break;
        }
        case DataType::Int64: {
            const int64_t* src = col.data<int64_t>();
            int64_t* dst = res->data<int64_t>();
            int64_t fill_val = static_cast<int64_t>(value);
            for (size_t i = 0; i < len; ++i) {
                dst[i] = is_null(col, i) ? fill_val : src[i];
            }
            break;
        }
        case DataType::UInt8: {
            const uint8_t* src = col.data<uint8_t>();
            uint8_t* dst = res->data<uint8_t>();
            uint8_t fill_val = static_cast<uint8_t>(value);
            for (size_t i = 0; i < len; ++i) {
                dst[i] = is_null(col, i) ? fill_val : src[i];
            }
            break;
        }
        case DataType::String:
        case DataType::Categorical: {
            std::vector<std::string> str_vals;
            str_vals.reserve(len);
            std::string fill_str = std::to_string(value);
            for (size_t i = 0; i < len; ++i) {
                if (is_null(col, i)) {
                    str_vals.push_back(fill_str);
                } else {
                    str_vals.emplace_back(col.get_string(i));
                }
            }
            return Column::from_strings(str_vals, col.device(), col.name());
        }
        default:
            throw std::runtime_error("Unsupported type for fill_null_scalar");
    }

    return res;
}

std::shared_ptr<Column> fill_null_string(const Column& col, const std::string& value) {
    size_t len = col.size();
    std::vector<std::string> str_vals;
    str_vals.reserve(len);
    for (size_t i = 0; i < len; ++i) {
        if (is_null(col, i)) {
            str_vals.push_back(value);
        } else {
            str_vals.emplace_back(col.get_string(i));
        }
    }
    return Column::from_strings(str_vals, col.device(), col.name());
}

template<typename T>
static void apply_fill_strategy(const Column& col, Column& dst_col, const std::string& strategy) {
    size_t len = col.size();
    const T* src = col.data<T>();
    T* dst = dst_col.data<T>();

    if (strategy == "forward" || strategy == "ffill") {
        T last_val = 0;
        bool has_val = false;
        for (size_t i = 0; i < len; ++i) {
            if (is_null(col, i)) {
                dst[i] = has_val ? last_val : 0;
            } else {
                last_val = src[i];
                has_val = true;
                dst[i] = src[i];
            }
        }
    } else if (strategy == "backward" || strategy == "bfill") {
        T next_val = 0;
        bool has_val = false;
        for (size_t i = len; i > 0; --i) {
            size_t idx = i - 1;
            if (is_null(col, idx)) {
                dst[idx] = has_val ? next_val : 0;
            } else {
                next_val = src[idx];
                has_val = true;
                dst[idx] = src[idx];
            }
        }
    } else if (strategy == "mean") {
        double sum = 0.0;
        size_t count = 0;
        for (size_t i = 0; i < len; ++i) {
            if (!is_null(col, i)) {
                sum += static_cast<double>(src[i]);
                count++;
            }
        }
        T fill_val = (count > 0) ? static_cast<T>(sum / count) : 0;
        for (size_t i = 0; i < len; ++i) {
            dst[i] = is_null(col, i) ? fill_val : src[i];
        }
    } else if (strategy == "min") {
        T min_val = std::numeric_limits<T>::max();
        bool has_val = false;
        for (size_t i = 0; i < len; ++i) {
            if (!is_null(col, i)) {
                if (!has_val || src[i] < min_val) {
                    min_val = src[i];
                    has_val = true;
                }
            }
        }
        T fill_val = has_val ? min_val : 0;
        for (size_t i = 0; i < len; ++i) {
            dst[i] = is_null(col, i) ? fill_val : src[i];
        }
    } else if (strategy == "max") {
        T max_val = std::numeric_limits<T>::lowest();
        bool has_val = false;
        for (size_t i = 0; i < len; ++i) {
            if (!is_null(col, i)) {
                if (!has_val || src[i] > max_val) {
                    max_val = src[i];
                    has_val = true;
                }
            }
        }
        T fill_val = has_val ? max_val : 0;
        for (size_t i = 0; i < len; ++i) {
            dst[i] = is_null(col, i) ? fill_val : src[i];
        }
    } else if (strategy == "zero") {
        for (size_t i = 0; i < len; ++i) {
            dst[i] = is_null(col, i) ? 0 : src[i];
        }
    } else {
        throw std::invalid_argument("Unknown fill_null strategy: " + strategy);
    }
}

std::shared_ptr<Column> fill_null_strategy(const Column& col, const std::string& strategy) {
    size_t len = col.size();

    if (col.type() == DataType::String || col.type() == DataType::Categorical) {
        std::vector<std::string> str_vals(len);
        if (strategy == "forward" || strategy == "ffill") {
            std::string last_val = "";
            bool has_val = false;
            for (size_t i = 0; i < len; ++i) {
                if (is_null(col, i)) {
                    str_vals[i] = has_val ? last_val : "";
                } else {
                    last_val = std::string(col.get_string(i));
                    has_val = true;
                    str_vals[i] = last_val;
                }
            }
        } else if (strategy == "backward" || strategy == "bfill") {
            std::string next_val = "";
            bool has_val = false;
            for (size_t i = len; i > 0; --i) {
                size_t idx = i - 1;
                if (is_null(col, idx)) {
                    str_vals[idx] = has_val ? next_val : "";
                } else {
                    next_val = std::string(col.get_string(idx));
                    has_val = true;
                    str_vals[idx] = next_val;
                }
            }
        } else {
            for (size_t i = 0; i < len; ++i) {
                str_vals[i] = is_null(col, i) ? "" : std::string(col.get_string(i));
            }
        }
        return Column::from_strings(str_vals, col.device(), col.name());
    }

    auto res = Column::create(col.type(), len, col.device(), col.name());
    switch (col.type()) {
        case DataType::Float32: apply_fill_strategy<float>(col, *res, strategy); break;
        case DataType::Float64: apply_fill_strategy<double>(col, *res, strategy); break;
        case DataType::Int32:   apply_fill_strategy<int32_t>(col, *res, strategy); break;
        case DataType::Int64:   apply_fill_strategy<int64_t>(col, *res, strategy); break;
        case DataType::UInt8:   apply_fill_strategy<uint8_t>(col, *res, strategy); break;
        default:
            throw std::runtime_error("Unsupported column type for fill_null_strategy");
    }

    return res;
}

std::shared_ptr<Column> drop_nulls(const Column& col) {
    size_t len = col.size();
    std::vector<size_t> valid_indices;
    valid_indices.reserve(len);

    for (size_t i = 0; i < len; ++i) {
        if (!is_null(col, i)) {
            valid_indices.push_back(i);
        }
    }

    size_t new_len = valid_indices.size();

    if (col.type() == DataType::String || col.type() == DataType::Categorical) {
        std::vector<std::string> str_vals;
        str_vals.reserve(new_len);
        for (size_t idx : valid_indices) {
            str_vals.emplace_back(col.get_string(idx));
        }
        return Column::from_strings(str_vals, col.device(), col.name());
    }

    auto res = Column::create(col.type(), new_len, col.device(), col.name());
    switch (col.type()) {
        case DataType::Float32: {
            const float* src = col.data<float>();
            float* dst = res->data<float>();
            for (size_t i = 0; i < new_len; ++i) dst[i] = src[valid_indices[i]];
            break;
        }
        case DataType::Float64: {
            const double* src = col.data<double>();
            double* dst = res->data<double>();
            for (size_t i = 0; i < new_len; ++i) dst[i] = src[valid_indices[i]];
            break;
        }
        case DataType::Int32: {
            const int32_t* src = col.data<int32_t>();
            int32_t* dst = res->data<int32_t>();
            for (size_t i = 0; i < new_len; ++i) dst[i] = src[valid_indices[i]];
            break;
        }
        case DataType::Int64: {
            const int64_t* src = col.data<int64_t>();
            int64_t* dst = res->data<int64_t>();
            for (size_t i = 0; i < new_len; ++i) dst[i] = src[valid_indices[i]];
            break;
        }
        case DataType::UInt8: {
            const uint8_t* src = col.data<uint8_t>();
            uint8_t* dst = res->data<uint8_t>();
            for (size_t i = 0; i < new_len; ++i) dst[i] = src[valid_indices[i]];
            break;
        }
        default:
            throw std::runtime_error("Unsupported type for drop_nulls");
    }

    return res;
}

std::shared_ptr<Table> drop_nulls(const Table& tbl, const std::vector<std::string>& subset) {
    size_t num_rows = tbl.num_rows();
    if (num_rows == 0) return std::make_shared<Table>();

    std::vector<std::shared_ptr<Column>> check_cols;
    if (subset.empty()) {
        for (size_t c = 0; c < tbl.num_columns(); ++c) {
            check_cols.push_back(tbl.get_column(c));
        }
    } else {
        for (const auto& name : subset) {
            auto col = tbl.get_column(name);
            if (col) check_cols.push_back(col);
        }
    }

    std::vector<size_t> valid_rows;
    valid_rows.reserve(num_rows);

    for (size_t r = 0; r < num_rows; ++r) {
        bool row_has_null = false;
        for (const auto& col : check_cols) {
            if (is_null(*col, r)) {
                row_has_null = true;
                break;
            }
        }
        if (!row_has_null) {
            valid_rows.push_back(r);
        }
    }

    size_t new_rows = valid_rows.size();
    std::vector<std::shared_ptr<Column>> new_cols;
    new_cols.reserve(tbl.num_columns());

    for (size_t c = 0; c < tbl.num_columns(); ++c) {
        auto col = tbl.get_column(c);
        if (col->type() == DataType::String || col->type() == DataType::Categorical) {
            std::vector<std::string> str_vals;
            str_vals.reserve(new_rows);
            for (size_t r : valid_rows) {
                str_vals.emplace_back(col->get_string(r));
            }
            new_cols.push_back(Column::from_strings(str_vals, col->device(), col->name()));
        } else {
            auto new_col = Column::create(col->type(), new_rows, col->device(), col->name());
            switch (col->type()) {
                case DataType::Float32: {
                    const float* src = col->data<float>();
                    float* dst = new_col->data<float>();
                    for (size_t i = 0; i < new_rows; ++i) dst[i] = src[valid_rows[i]];
                    break;
                }
                case DataType::Float64: {
                    const double* src = col->data<double>();
                    double* dst = new_col->data<double>();
                    for (size_t i = 0; i < new_rows; ++i) dst[i] = src[valid_rows[i]];
                    break;
                }
                case DataType::Int32: {
                    const int32_t* src = col->data<int32_t>();
                    int32_t* dst = new_col->data<int32_t>();
                    for (size_t i = 0; i < new_rows; ++i) dst[i] = src[valid_rows[i]];
                    break;
                }
                case DataType::Int64: {
                    const int64_t* src = col->data<int64_t>();
                    int64_t* dst = new_col->data<int64_t>();
                    for (size_t i = 0; i < new_rows; ++i) dst[i] = src[valid_rows[i]];
                    break;
                }
                case DataType::UInt8: {
                    const uint8_t* src = col->data<uint8_t>();
                    uint8_t* dst = new_col->data<uint8_t>();
                    for (size_t i = 0; i < new_rows; ++i) dst[i] = src[valid_rows[i]];
                    break;
                }
                default:
                    break;
            }
            new_cols.push_back(new_col);
        }
    }

    return std::make_shared<Table>(new_cols);
}

std::shared_ptr<Column> set_null_mask(const Column& col, const Column& mask) {
    size_t len = col.size();
    if (mask.size() != len) {
        throw std::invalid_argument("Mask size does not match column size");
    }

    auto bm = create_null_bitmap(len, true, col.device());
    uint8_t* bm_ptr = bm->as<uint8_t>();

    const uint8_t* mask_data = mask.data<uint8_t>();
    for (size_t i = 0; i < len; ++i) {
        bool is_masked_null = (mask_data && mask_data[i] != 0);
        bool orig_is_null = is_null(col, i);
        if (is_masked_null || orig_is_null) {
            set_null_bit(bm_ptr, i, false);
        } else {
            set_null_bit(bm_ptr, i, true);
        }
    }

    std::shared_ptr<Column> res;
    if (col.type() == DataType::String) {
        std::vector<std::string> str_vals;
        str_vals.reserve(len);
        for (size_t i = 0; i < len; ++i) {
            str_vals.emplace_back(col.get_string(i));
        }
        res = Column::from_strings(str_vals, col.device(), col.name());
    } else {
        const size_t bytes = col.buffer() ? col.buffer()->size() : 0;
        res = std::make_shared<Column>(col.type(), len,
            Buffer::create(bytes, col.device()), nullptr, col.name());
        res->set_categories(col.categories());
        res->set_ordered(col.is_ordered());
        res->set_dimension(col.dimension());
        res->set_decimal_metadata(col.decimal_precision(), col.decimal_scale());
        if (col.buffer() && res->buffer()) {
            std::memcpy(res->buffer()->data(), col.buffer()->data(), bytes);
        }
    }

    res->set_null_bitmap(bm);
    return res;
}

} // namespace nulls
} // namespace openkl
