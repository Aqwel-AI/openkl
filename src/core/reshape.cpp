#include "openkl/analytics/reshape.hpp"
#include <algorithm>
#include <unordered_set>
#include <sstream>
#include <cmath>
#include <stdexcept>

namespace openkl {
namespace reshape {

namespace {

inline std::string get_cell_as_string(const Column& col, size_t row) {
    switch (col.type()) {
        case DataType::String:
        case DataType::Categorical:
            return std::string(col.get_string(row));
        case DataType::Int64:
            return std::to_string(col.data<int64_t>()[row]);
        case DataType::Int32:
            return std::to_string(col.data<int32_t>()[row]);
        case DataType::UInt8:
        case DataType::Bool:
            return std::to_string(static_cast<int>(col.data<uint8_t>()[row]));
        case DataType::Float64: {
            double v = col.data<double>()[row];
            if (v == std::floor(v)) return std::to_string(static_cast<int64_t>(v));
            return std::to_string(v);
        }
        case DataType::Float32: {
            float v = col.data<float>()[row];
            if (v == std::floor(v)) return std::to_string(static_cast<int64_t>(v));
            return std::to_string(v);
        }
        case DataType::Timestamp:
            return std::to_string(col.data<int64_t>()[row]);
        default:
            return std::to_string(row);
    }
}

inline double get_cell_as_double(const Column& col, size_t row) {
    switch (col.type()) {
        case DataType::Float64:
            return col.data<double>()[row];
        case DataType::Float32:
            return static_cast<double>(col.data<float>()[row]);
        case DataType::Int64:
            return static_cast<double>(col.data<int64_t>()[row]);
        case DataType::Int32:
            return static_cast<double>(col.data<int32_t>()[row]);
        case DataType::UInt8:
        case DataType::Bool:
            return static_cast<double>(col.data<uint8_t>()[row]);
        default:
            return 0.0;
    }
}

inline bool is_numeric_column(const Column& col) {
    auto dt = col.type();
    return dt == DataType::Float32 || dt == DataType::Float64 ||
           dt == DataType::Int32 || dt == DataType::Int64 ||
           dt == DataType::UInt8 || dt == DataType::Bool;
}

} // anonymous namespace

// ==============================================================================
// 1. Melt / Unpivot
// ==============================================================================

std::shared_ptr<Table> melt(const Table& table,
                            const std::vector<std::string>& id_vars,
                            const std::vector<std::string>& value_vars,
                            const std::string& var_name,
                            const std::string& value_name) {
    size_t num_rows = table.num_rows();
    if (num_rows == 0) {
        return Table::create({});
    }

    std::unordered_set<std::string> id_set(id_vars.begin(), id_vars.end());
    std::vector<std::string> actual_value_vars;

    if (!value_vars.empty()) {
        for (const auto& v : value_vars) {
            if (table.has_column(v)) {
                actual_value_vars.push_back(v);
            }
        }
    } else {
        for (const auto& name : table.column_names()) {
            if (id_set.find(name) == id_set.end()) {
                actual_value_vars.push_back(name);
            }
        }
    }

    if (actual_value_vars.empty()) {
        return Table::create({});
    }

    size_t num_val_vars = actual_value_vars.size();
    size_t total_out_rows = num_rows * num_val_vars;

    std::vector<std::shared_ptr<Column>> out_columns;

    // 1. Replicate id_vars
    for (const auto& id_col_name : id_vars) {
        auto col = table.get_column(id_col_name);
        if (!col) continue;

        switch (col->type()) {
            case DataType::Int64: {
                std::vector<int64_t> out(total_out_rows);
                const int64_t* src = col->data<int64_t>();
                for (size_t v = 0; v < num_val_vars; ++v) {
                    std::copy(src, src + num_rows, out.begin() + v * num_rows);
                }
                out_columns.push_back(Column::from_vector(out, DeviceType::CPU, id_col_name));
                break;
            }
            case DataType::Int32: {
                std::vector<int32_t> out(total_out_rows);
                const int32_t* src = col->data<int32_t>();
                for (size_t v = 0; v < num_val_vars; ++v) {
                    std::copy(src, src + num_rows, out.begin() + v * num_rows);
                }
                out_columns.push_back(Column::from_vector(out, DeviceType::CPU, id_col_name));
                break;
            }
            case DataType::Float64: {
                std::vector<double> out(total_out_rows);
                const double* src = col->data<double>();
                for (size_t v = 0; v < num_val_vars; ++v) {
                    std::copy(src, src + num_rows, out.begin() + v * num_rows);
                }
                out_columns.push_back(Column::from_vector(out, DeviceType::CPU, id_col_name));
                break;
            }
            case DataType::Float32: {
                std::vector<float> out(total_out_rows);
                const float* src = col->data<float>();
                for (size_t v = 0; v < num_val_vars; ++v) {
                    std::copy(src, src + num_rows, out.begin() + v * num_rows);
                }
                out_columns.push_back(Column::from_vector(out, DeviceType::CPU, id_col_name));
                break;
            }
            case DataType::String:
            case DataType::Categorical: {
                std::vector<std::string> out(total_out_rows);
                for (size_t v = 0; v < num_val_vars; ++v) {
                    for (size_t r = 0; r < num_rows; ++r) {
                        out[v * num_rows + r] = std::string(col->get_string(r));
                    }
                }
                out_columns.push_back(Column::from_strings(out, DeviceType::CPU, id_col_name));
                break;
            }
            default:
                break;
        }
    }

    // 2. Generate var_name column (stores column name of each variable)
    std::vector<std::string> var_col_data(total_out_rows);
    for (size_t v = 0; v < num_val_vars; ++v) {
        const std::string& name = actual_value_vars[v];
        for (size_t r = 0; r < num_rows; ++r) {
            var_col_data[v * num_rows + r] = name;
        }
    }
    out_columns.push_back(Column::from_strings(var_col_data, DeviceType::CPU, var_name));

    // 3. Generate value_name column
    bool all_numeric = true;
    for (const auto& name : actual_value_vars) {
        auto col = table.get_column(name);
        if (!col || !is_numeric_column(*col)) {
            all_numeric = false;
            break;
        }
    }

    if (all_numeric) {
        std::vector<double> val_data(total_out_rows);
        for (size_t v = 0; v < num_val_vars; ++v) {
            auto col = table.get_column(actual_value_vars[v]);
            for (size_t r = 0; r < num_rows; ++r) {
                val_data[v * num_rows + r] = get_cell_as_double(*col, r);
            }
        }
        out_columns.push_back(Column::from_vector(val_data, DeviceType::CPU, value_name));
    } else {
        std::vector<std::string> val_data(total_out_rows);
        for (size_t v = 0; v < num_val_vars; ++v) {
            auto col = table.get_column(actual_value_vars[v]);
            for (size_t r = 0; r < num_rows; ++r) {
                val_data[v * num_rows + r] = get_cell_as_string(*col, r);
            }
        }
        out_columns.push_back(Column::from_strings(val_data, DeviceType::CPU, value_name));
    }

    return Table::create(out_columns);
}

// ==============================================================================
// 2. Pivot Table
// ==============================================================================

struct PivotCell {
    double sum = 0.0;
    size_t count = 0;
    double min_val = 1e30;
    double max_val = -1e30;
    bool has_val = false;
};

std::shared_ptr<Table> pivot_table(const Table& table,
                                   const std::string& index_col_name,
                                   const std::string& columns_col_name,
                                   const std::string& values_col_name,
                                   AggType agg,
                                   double fill_value) {
    size_t num_rows = table.num_rows();
    if (num_rows == 0) {
        return Table::create({});
    }

    auto idx_col = table.get_column(index_col_name);
    auto col_col = table.get_column(columns_col_name);
    auto val_col = table.get_column(values_col_name);

    if (!idx_col || !col_col || !val_col) {
        throw std::invalid_argument("pivot_table: index, columns, or values column not found");
    }

    // 1. Collect distinct index values preserving encounter order
    std::unordered_map<std::string, size_t> index_map;
    std::vector<std::string> row_keys;

    // 2. Collect distinct column values preserving encounter order
    std::unordered_map<std::string, size_t> column_map;
    std::vector<std::string> col_keys;

    for (size_t r = 0; r < num_rows; ++r) {
        std::string ik = get_cell_as_string(*idx_col, r);
        if (index_map.find(ik) == index_map.end()) {
            index_map[ik] = row_keys.size();
            row_keys.push_back(ik);
        }

        std::string ck = get_cell_as_string(*col_col, r);
        if (column_map.find(ck) == column_map.end()) {
            column_map[ck] = col_keys.size();
            col_keys.push_back(ck);
        }
    }

    size_t num_rows_out = row_keys.size();
    size_t num_cols_out = col_keys.size();

    std::vector<std::vector<PivotCell>> grid(num_rows_out, std::vector<PivotCell>(num_cols_out));

    // 3. Accumulate cell stats
    for (size_t r = 0; r < num_rows; ++r) {
        std::string ik = get_cell_as_string(*idx_col, r);
        std::string ck = get_cell_as_string(*col_col, r);
        double val = get_cell_as_double(*val_col, r);

        size_t row_idx = index_map[ik];
        size_t col_idx = column_map[ck];

        auto& cell = grid[row_idx][col_idx];
        cell.sum += val;
        cell.count += 1;
        if (!cell.has_val) {
            cell.min_val = val;
            cell.max_val = val;
            cell.has_val = true;
        } else {
            if (val < cell.min_val) cell.min_val = val;
            if (val > cell.max_val) cell.max_val = val;
        }
    }

    // 4. Construct output columns
    std::vector<std::shared_ptr<Column>> out_columns;

    // Index column: keep original type if integer/string
    if (idx_col->type() == DataType::Int64) {
        std::vector<int64_t> ids(num_rows_out);
        for (size_t i = 0; i < num_rows_out; ++i) {
            ids[i] = std::stoll(row_keys[i]);
        }
        out_columns.push_back(Column::from_vector(ids, DeviceType::CPU, index_col_name));
    } else {
        out_columns.push_back(Column::from_strings(row_keys, DeviceType::CPU, index_col_name));
    }

    // Value columns named after col_keys
    for (size_t c = 0; c < num_cols_out; ++c) {
        std::vector<double> col_vals(num_rows_out);
        for (size_t r = 0; r < num_rows_out; ++r) {
            const auto& cell = grid[r][c];
            if (!cell.has_val) {
                col_vals[r] = fill_value;
            } else {
                switch (agg) {
                    case AggType::Sum:
                        col_vals[r] = cell.sum;
                        break;
                    case AggType::Mean:
                        col_vals[r] = (cell.count > 0) ? (cell.sum / cell.count) : fill_value;
                        break;
                    case AggType::Count:
                        col_vals[r] = static_cast<double>(cell.count);
                        break;
                    case AggType::Min:
                        col_vals[r] = cell.min_val;
                        break;
                    case AggType::Max:
                        col_vals[r] = cell.max_val;
                        break;
                    default:
                        col_vals[r] = cell.sum;
                        break;
                }
            }
        }
        out_columns.push_back(Column::from_vector(col_vals, DeviceType::CPU, col_keys[c]));
    }

    return Table::create(out_columns);
}

// ==============================================================================
// 3. Crosstab
// ==============================================================================

std::shared_ptr<Table> crosstab(const Table& table,
                                const std::string& index_col_name,
                                const std::string& columns_col_name,
                                bool margins,
                                const std::string& margins_name) {
    size_t num_rows = table.num_rows();
    if (num_rows == 0) {
        return Table::create({});
    }

    auto idx_col = table.get_column(index_col_name);
    auto col_col = table.get_column(columns_col_name);

    if (!idx_col || !col_col) {
        throw std::invalid_argument("crosstab: index or columns column not found");
    }

    std::unordered_map<std::string, size_t> index_map;
    std::vector<std::string> row_keys;
    std::unordered_map<std::string, size_t> column_map;
    std::vector<std::string> col_keys;

    for (size_t r = 0; r < num_rows; ++r) {
        std::string ik = get_cell_as_string(*idx_col, r);
        if (index_map.find(ik) == index_map.end()) {
            index_map[ik] = row_keys.size();
            row_keys.push_back(ik);
        }

        std::string ck = get_cell_as_string(*col_col, r);
        if (column_map.find(ck) == column_map.end()) {
            column_map[ck] = col_keys.size();
            col_keys.push_back(ck);
        }
    }

    size_t num_rows_out = row_keys.size();
    size_t num_cols_out = col_keys.size();

    std::vector<std::vector<int64_t>> grid(num_rows_out, std::vector<int64_t>(num_cols_out, 0));

    for (size_t r = 0; r < num_rows; ++r) {
        std::string ik = get_cell_as_string(*idx_col, r);
        std::string ck = get_cell_as_string(*col_col, r);
        grid[index_map[ik]][column_map[ck]] += 1;
    }

    std::vector<std::shared_ptr<Column>> out_columns;

    if (!margins) {
        out_columns.push_back(Column::from_strings(row_keys, DeviceType::CPU, index_col_name));
        for (size_t c = 0; c < num_cols_out; ++c) {
            std::vector<int64_t> col_vals(num_rows_out);
            for (size_t r = 0; r < num_rows_out; ++r) {
                col_vals[r] = grid[r][c];
            }
            out_columns.push_back(Column::from_vector(col_vals, DeviceType::CPU, col_keys[c]));
        }
    } else {
        // Margins: Add "All" row and "All" column
        auto rows_with_margin = row_keys;
        rows_with_margin.push_back(margins_name);
        out_columns.push_back(Column::from_strings(rows_with_margin, DeviceType::CPU, index_col_name));

        std::vector<int64_t> col_totals(num_cols_out, 0);

        for (size_t c = 0; c < num_cols_out; ++c) {
            std::vector<int64_t> col_vals(num_rows_out + 1);
            int64_t total = 0;
            for (size_t r = 0; r < num_rows_out; ++r) {
                col_vals[r] = grid[r][c];
                total += grid[r][c];
            }
            col_vals[num_rows_out] = total; // margin row total
            col_totals[c] = total;
            out_columns.push_back(Column::from_vector(col_vals, DeviceType::CPU, col_keys[c]));
        }

        // Margin Column ("All")
        std::vector<int64_t> margin_col(num_rows_out + 1, 0);
        int64_t grand_total = 0;
        for (size_t r = 0; r < num_rows_out; ++r) {
            int64_t row_sum = 0;
            for (size_t c = 0; c < num_cols_out; ++c) {
                row_sum += grid[r][c];
            }
            margin_col[r] = row_sum;
            grand_total += row_sum;
        }
        margin_col[num_rows_out] = grand_total;
        out_columns.push_back(Column::from_vector(margin_col, DeviceType::CPU, margins_name));
    }

    return Table::create(out_columns);
}

// ==============================================================================
// 4. Explode
// ==============================================================================

std::shared_ptr<Table> explode(const Table& table,
                               const std::string& column_name,
                               char delimiter) {
    size_t num_rows = table.num_rows();
    if (num_rows == 0) {
        return Table::create({});
    }

    auto target_col = table.get_column(column_name);
    if (!target_col) {
        throw std::invalid_argument("explode: column '" + column_name + "' not found");
    }

    // Split target elements
    std::vector<std::vector<std::string>> split_elements(num_rows);
    size_t total_out_rows = 0;

    for (size_t r = 0; r < num_rows; ++r) {
        std::string raw = get_cell_as_string(*target_col, r);
        // Strip outer brackets/braces/parentheses if present e.g. ["a", "b"] or [a, b]
        size_t b_start = raw.find_first_not_of(" \t\r\n");
        size_t b_end = raw.find_last_not_of(" \t\r\n");
        if (b_start != std::string::npos && b_end != std::string::npos && b_end > b_start) {
            if ((raw[b_start] == '[' && raw[b_end] == ']') ||
                (raw[b_start] == '(' && raw[b_end] == ')') ||
                (raw[b_start] == '{' && raw[b_end] == '}')) {
                raw = raw.substr(b_start + 1, b_end - b_start - 1);
            }
        }

        std::vector<std::string> parts;
        std::string item;
        std::stringstream ss(raw);
        while (std::getline(ss, item, delimiter)) {
            // Trim whitespace
            size_t start = item.find_first_not_of(" \t\r\n");
            size_t end = item.find_last_not_of(" \t\r\n");
            if (start != std::string::npos && end != std::string::npos) {
                item = item.substr(start, end - start + 1);
            } else {
                item.clear();
            }

            // Strip surrounding quotes if present
            if (item.length() >= 2) {
                if ((item.front() == '"' && item.back() == '"') ||
                    (item.front() == '\'' && item.back() == '\'')) {
                    item = item.substr(1, item.length() - 2);
                }
            }

            if (!item.empty()) {
                parts.push_back(item);
            }
        }
        if (parts.empty()) {
            parts.push_back("");
        }
        total_out_rows += parts.size();
        split_elements[r] = std::move(parts);
    }

    std::vector<std::shared_ptr<Column>> out_columns;

    for (const auto& col_name : table.column_names()) {
        auto col = table.get_column(col_name);
        if (col_name == column_name) {
            std::vector<std::string> exploded_vals;
            exploded_vals.reserve(total_out_rows);
            for (size_t r = 0; r < num_rows; ++r) {
                for (const auto& part : split_elements[r]) {
                    exploded_vals.push_back(part);
                }
            }
            out_columns.push_back(Column::from_strings(exploded_vals, DeviceType::CPU, column_name));
        } else {
            // Replicate row values
            switch (col->type()) {
                case DataType::Int64: {
                    std::vector<int64_t> out;
                    out.reserve(total_out_rows);
                    const int64_t* src = col->data<int64_t>();
                    for (size_t r = 0; r < num_rows; ++r) {
                        for (size_t k = 0; k < split_elements[r].size(); ++k) {
                            out.push_back(src[r]);
                        }
                    }
                    out_columns.push_back(Column::from_vector(out, DeviceType::CPU, col_name));
                    break;
                }
                case DataType::Int32: {
                    std::vector<int32_t> out;
                    out.reserve(total_out_rows);
                    const int32_t* src = col->data<int32_t>();
                    for (size_t r = 0; r < num_rows; ++r) {
                        for (size_t k = 0; k < split_elements[r].size(); ++k) {
                            out.push_back(src[r]);
                        }
                    }
                    out_columns.push_back(Column::from_vector(out, DeviceType::CPU, col_name));
                    break;
                }
                case DataType::Float64: {
                    std::vector<double> out;
                    out.reserve(total_out_rows);
                    const double* src = col->data<double>();
                    for (size_t r = 0; r < num_rows; ++r) {
                        for (size_t k = 0; k < split_elements[r].size(); ++k) {
                            out.push_back(src[r]);
                        }
                    }
                    out_columns.push_back(Column::from_vector(out, DeviceType::CPU, col_name));
                    break;
                }
                case DataType::Float32: {
                    std::vector<float> out;
                    out.reserve(total_out_rows);
                    const float* src = col->data<float>();
                    for (size_t r = 0; r < num_rows; ++r) {
                        for (size_t k = 0; k < split_elements[r].size(); ++k) {
                            out.push_back(src[r]);
                        }
                    }
                    out_columns.push_back(Column::from_vector(out, DeviceType::CPU, col_name));
                    break;
                }
                default: {
                    std::vector<std::string> out;
                    out.reserve(total_out_rows);
                    for (size_t r = 0; r < num_rows; ++r) {
                        std::string s = std::string(col->get_string(r));
                        for (size_t k = 0; k < split_elements[r].size(); ++k) {
                            out.push_back(s);
                        }
                    }
                    out_columns.push_back(Column::from_strings(out, DeviceType::CPU, col_name));
                    break;
                }
            }
        }
    }

    return Table::create(out_columns);
}

} // namespace reshape
} // namespace openkl
