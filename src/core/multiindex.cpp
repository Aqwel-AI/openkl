#include "openkl/core/multiindex.hpp"
#include <stdexcept>
#include <algorithm>
#include <set>
#include <map>

namespace openkl {
namespace multiindex {

MultiIndex::MultiIndex(std::vector<std::string> names, std::vector<std::vector<std::string>> levels_data)
    : names_(std::move(names)), levels_data_(std::move(levels_data)) {
    length_ = levels_data_.empty() ? 0 : levels_data_[0].size();
    if (names_.empty() && !levels_data_.empty()) {
        for (size_t i = 0; i < levels_data_.size(); ++i) {
            names_.push_back("level_" + std::to_string(i));
        }
    }
}

const std::vector<std::string>& MultiIndex::get_level(size_t level_idx) const {
    if (level_idx >= levels_data_.size()) {
        throw std::out_of_range("Level index out of range in MultiIndex");
    }
    return levels_data_[level_idx];
}

std::vector<std::string> MultiIndex::get_tuple(size_t row_idx) const {
    if (row_idx >= length_) {
        throw std::out_of_range("Row index out of range in MultiIndex");
    }
    std::vector<std::string> t;
    t.reserve(levels_data_.size());
    for (size_t l = 0; l < levels_data_.size(); ++l) {
        t.push_back(levels_data_[l][row_idx]);
    }
    return t;
}

std::string MultiIndex::get_value(size_t row_idx, size_t level_idx) const {
    if (level_idx >= levels_data_.size() || row_idx >= length_) {
        throw std::out_of_range("Index out of range in MultiIndex");
    }
    return levels_data_[level_idx][row_idx];
}

std::vector<size_t> MultiIndex::find_matches(const std::string& key, size_t level_idx) const {
    if (level_idx >= levels_data_.size()) {
        throw std::out_of_range("Level index out of range in find_matches");
    }
    std::vector<size_t> matches;
    const auto& level = levels_data_[level_idx];
    for (size_t r = 0; r < length_; ++r) {
        if (level[r] == key) {
            matches.push_back(r);
        }
    }
    return matches;
}

std::shared_ptr<MultiIndex> MultiIndex::slice(const std::vector<size_t>& indices) const {
    std::vector<std::vector<std::string>> new_levels(levels_data_.size());
    for (size_t l = 0; l < levels_data_.size(); ++l) {
        new_levels[l].reserve(indices.size());
        for (size_t idx : indices) {
            if (idx < length_) {
                new_levels[l].push_back(levels_data_[l][idx]);
            }
        }
    }
    return std::make_shared<MultiIndex>(names_, std::move(new_levels));
}

std::shared_ptr<MultiIndex> MultiIndex::drop_level(size_t level_idx) const {
    if (level_idx >= levels_data_.size()) {
        throw std::out_of_range("Level index out of range in drop_level");
    }
    std::vector<std::string> new_names;
    std::vector<std::vector<std::string>> new_levels;
    for (size_t l = 0; l < levels_data_.size(); ++l) {
        if (l != level_idx) {
            new_names.push_back(names_[l]);
            new_levels.push_back(levels_data_[l]);
        }
    }
    return std::make_shared<MultiIndex>(std::move(new_names), std::move(new_levels));
}

std::shared_ptr<MultiIndex> MultiIndex::from_tuples(
    const std::vector<std::vector<std::string>>& tuples,
    const std::vector<std::string>& names
) {
    if (tuples.empty()) {
        return std::make_shared<MultiIndex>(names, std::vector<std::vector<std::string>>());
    }
    size_t num_levels = tuples[0].size();
    size_t num_rows = tuples.size();
    std::vector<std::vector<std::string>> levels(num_levels, std::vector<std::string>(num_rows));
    for (size_t r = 0; r < num_rows; ++r) {
        for (size_t l = 0; l < num_levels; ++l) {
            levels[l][r] = (l < tuples[r].size()) ? tuples[r][l] : "";
        }
    }
    std::vector<std::string> final_names = names;
    if (final_names.size() < num_levels) {
        for (size_t l = final_names.size(); l < num_levels; ++l) {
            final_names.push_back("level_" + std::to_string(l));
        }
    }
    return std::make_shared<MultiIndex>(std::move(final_names), std::move(levels));
}

std::shared_ptr<MultiIndex> MultiIndex::from_arrays(
    const std::vector<std::vector<std::string>>& arrays,
    const std::vector<std::string>& names
) {
    size_t num_levels = arrays.size();
    std::vector<std::string> final_names = names;
    if (final_names.size() < num_levels) {
        for (size_t l = final_names.size(); l < num_levels; ++l) {
            final_names.push_back("level_" + std::to_string(l));
        }
    }
    return std::make_shared<MultiIndex>(std::move(final_names), arrays);
}

// Slice a table by row indices
static std::shared_ptr<Table> slice_table_rows(const Table& table, const std::vector<size_t>& rows) {
    size_t new_len = rows.size();
    std::vector<std::shared_ptr<Column>> sliced_cols;
    sliced_cols.reserve(table.num_columns());

    for (size_t c = 0; c < table.num_columns(); ++c) {
        auto col = table.get_column(c);
        if (col->type() == DataType::String || col->type() == DataType::Categorical) {
            std::vector<std::string> str_vals;
            str_vals.reserve(new_len);
            for (size_t r : rows) str_vals.emplace_back(col->get_string(r));
            sliced_cols.push_back(Column::from_strings(str_vals, col->device(), col->name()));
        } else {
            auto sc = Column::create(col->type(), new_len, col->device(), col->name());
            switch (col->type()) {
                case DataType::Float32: {
                    const float* s = col->data<float>();
                    float* d = sc->data<float>();
                    for (size_t i = 0; i < new_len; ++i) d[i] = s[rows[i]];
                    break;
                }
                case DataType::Float64: {
                    const double* s = col->data<double>();
                    double* d = sc->data<double>();
                    for (size_t i = 0; i < new_len; ++i) d[i] = s[rows[i]];
                    break;
                }
                case DataType::Int32: {
                    const int32_t* s = col->data<int32_t>();
                    int32_t* d = sc->data<int32_t>();
                    for (size_t i = 0; i < new_len; ++i) d[i] = s[rows[i]];
                    break;
                }
                case DataType::Int64:
                case DataType::Timestamp: {
                    const int64_t* s = col->data<int64_t>();
                    int64_t* d = sc->data<int64_t>();
                    for (size_t i = 0; i < new_len; ++i) d[i] = s[rows[i]];
                    break;
                }
                case DataType::UInt8:
                case DataType::Bool: {
                    const uint8_t* s = col->data<uint8_t>();
                    uint8_t* d = sc->data<uint8_t>();
                    for (size_t i = 0; i < new_len; ++i) d[i] = s[rows[i]];
                    break;
                }
                default: break;
            }
            sliced_cols.push_back(sc);
        }
    }
    return std::make_shared<Table>(sliced_cols);
}

XSResult xs(const Table& table, const MultiIndex& index, const std::string& key, size_t level_idx) {
    auto matching_rows = index.find_matches(key, level_idx);
    auto sliced_tbl = slice_table_rows(table, matching_rows);
    auto sliced_idx = index.slice(matching_rows);
    auto new_idx = (index.nlevels() > 1) ? sliced_idx->drop_level(level_idx) : sliced_idx;
    return {sliced_tbl, new_idx};
}

UnstackResult unstack(const Table& table, const MultiIndex& index, size_t level_idx) {
    if (index.nlevels() < 2) {
        throw std::invalid_argument("MultiIndex must have at least 2 levels to unstack");
    }
    if (level_idx >= index.nlevels()) {
        throw std::out_of_range("level_idx out of range in unstack");
    }

    size_t outer_level = (level_idx == 1) ? 0 : 1;
    const auto& outer_vals = index.get_level(outer_level);
    const auto& unstack_vals = index.get_level(level_idx);

    // Identify unique outer keys preserving appearance order
    std::vector<std::string> unique_outer;
    std::set<std::string> seen_outer;
    for (const auto& v : outer_vals) {
        if (seen_outer.insert(v).second) {
            unique_outer.push_back(v);
        }
    }

    // Identify unique unstack keys
    std::vector<std::string> unique_unstack;
    std::set<std::string> seen_unstack;
    for (const auto& v : unstack_vals) {
        if (seen_unstack.insert(v).second) {
            unique_unstack.push_back(v);
        }
    }

    // Create lookup: (outer, unstack) -> row in original table
    std::map<std::pair<std::string, std::string>, size_t> key_map;
    for (size_t r = 0; r < index.length(); ++r) {
        key_map[{outer_vals[r], unstack_vals[r]}] = r;
    }

    size_t num_out_rows = unique_outer.size();
    std::vector<std::shared_ptr<Column>> out_cols;

    // For each column in table and each unique unstack value, create an unstacked column
    for (size_t c = 0; c < table.num_columns(); ++c) {
        auto col = table.get_column(c);
        for (const auto& u_val : unique_unstack) {
            std::string col_name = col->name() + "_" + u_val;
            auto new_col = Column::create(col->type(), num_out_rows, col->device(), col_name);

            switch (col->type()) {
                case DataType::Float32: {
                    float* dst = new_col->data<float>();
                    const float* src = col->data<float>();
                    for (size_t i = 0; i < num_out_rows; ++i) {
                        auto it = key_map.find({unique_outer[i], u_val});
                        dst[i] = (it != key_map.end()) ? src[it->second] : 0.0f;
                    }
                    break;
                }
                case DataType::Float64: {
                    double* dst = new_col->data<double>();
                    const double* src = col->data<double>();
                    for (size_t i = 0; i < num_out_rows; ++i) {
                        auto it = key_map.find({unique_outer[i], u_val});
                        dst[i] = (it != key_map.end()) ? src[it->second] : 0.0;
                    }
                    break;
                }
                case DataType::Int32: {
                    int32_t* dst = new_col->data<int32_t>();
                    const int32_t* src = col->data<int32_t>();
                    for (size_t i = 0; i < num_out_rows; ++i) {
                        auto it = key_map.find({unique_outer[i], u_val});
                        dst[i] = (it != key_map.end()) ? src[it->second] : 0;
                    }
                    break;
                }
                case DataType::Int64:
                case DataType::Timestamp: {
                    int64_t* dst = new_col->data<int64_t>();
                    const int64_t* src = col->data<int64_t>();
                    for (size_t i = 0; i < num_out_rows; ++i) {
                        auto it = key_map.find({unique_outer[i], u_val});
                        dst[i] = (it != key_map.end()) ? src[it->second] : 0;
                    }
                    break;
                }
                default: break;
            }
            out_cols.push_back(new_col);
        }
    }

    auto out_tbl = std::make_shared<Table>(out_cols);
    auto new_idx = std::make_shared<MultiIndex>(
        std::vector<std::string>{index.names()[outer_level]},
        std::vector<std::vector<std::string>>{unique_outer}
    );
    return {out_tbl, new_idx};
}

StackResult stack(const Table& table, const MultiIndex& index, const std::vector<std::string>& columns_to_stack) {
    if (columns_to_stack.empty()) {
        throw std::invalid_argument("columns_to_stack cannot be empty in stack");
    }

    size_t num_rows = table.num_rows();
    size_t stack_dim = columns_to_stack.size();
    size_t new_rows = num_rows * stack_dim;

    // Create new multiindex with additional level for column names
    std::vector<std::string> new_names = index.names();
    new_names.push_back("level_" + std::to_string(new_names.size()));

    std::vector<std::vector<std::string>> new_levels(new_names.size(), std::vector<std::string>(new_rows));

    for (size_t l = 0; l < index.nlevels(); ++l) {
        const auto& orig_lvl = index.get_level(l);
        for (size_t r = 0; r < num_rows; ++r) {
            for (size_t s = 0; s < stack_dim; ++s) {
                new_levels[l][r * stack_dim + s] = orig_lvl[r];
            }
        }
    }

    // Set stacked column name as innermost level
    for (size_t r = 0; r < num_rows; ++r) {
        for (size_t s = 0; s < stack_dim; ++s) {
            new_levels[index.nlevels()][r * stack_dim + s] = columns_to_stack[s];
        }
    }

    // Gather stacked values into single column
    auto first_col = table.get_column(columns_to_stack[0]);
    DataType val_type = first_col ? first_col->type() : DataType::Float64;
    auto val_col = Column::create(val_type, new_rows, DeviceType::CPU, "value");

    for (size_t s = 0; s < stack_dim; ++s) {
        auto col = table.get_column(columns_to_stack[s]);
        if (!col) continue;

        if (val_type == DataType::Float64) {
            double* dst = val_col->data<double>();
            const double* src = col->data<double>();
            for (size_t r = 0; r < num_rows; ++r) dst[r * stack_dim + s] = src[r];
        } else if (val_type == DataType::Float32) {
            float* dst = val_col->data<float>();
            const float* src = col->data<float>();
            for (size_t r = 0; r < num_rows; ++r) dst[r * stack_dim + s] = src[r];
        } else if (val_type == DataType::Int32) {
            int32_t* dst = val_col->data<int32_t>();
            const int32_t* src = col->data<int32_t>();
            for (size_t r = 0; r < num_rows; ++r) dst[r * stack_dim + s] = src[r];
        } else if (val_type == DataType::Int64) {
            int64_t* dst = val_col->data<int64_t>();
            const int64_t* src = col->data<int64_t>();
            for (size_t r = 0; r < num_rows; ++r) dst[r * stack_dim + s] = src[r];
        }
    }

    auto out_tbl = std::make_shared<Table>(std::vector<std::shared_ptr<Column>>{val_col});
    auto new_idx = std::make_shared<MultiIndex>(std::move(new_names), std::move(new_levels));
    return {out_tbl, new_idx};
}

} // namespace multiindex
} // namespace openkl
