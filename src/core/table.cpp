#include "openkl/core/allocation_budget.hpp"
#include "openkl/core/table.hpp"
#include "openkl/compute/engine.hpp"
#include "openkl/analytics/relational.hpp"
#include "openkl/core/nulls.hpp"
#include <sstream>
#include <iomanip>
#include <algorithm>
#include <future>
#include <thread>

namespace openkl {

Table::Table(std::vector<std::shared_ptr<Column>> columns) {
    for (auto& col : columns) {
        add_column(col);
    }
}

void Table::rebuild_index() {
    name_to_index_.clear();
    for (size_t i = 0; i < columns_.size(); ++i) {
        if (columns_[i]) {
            name_to_index_[columns_[i]->name()] = i;
        }
    }
}

std::vector<std::string> Table::column_names() const {
    std::vector<std::string> names;
    names.reserve(columns_.size());
    for (const auto& col : columns_) {
        names.push_back(col ? col->name() : "");
    }
    return names;
}

bool Table::has_column(const std::string& name) const {
    return name_to_index_.find(name) != name_to_index_.end();
}

int Table::get_column_index(const std::string& name) const {
    auto it = name_to_index_.find(name);
    if (it != name_to_index_.end()) {
        return static_cast<int>(it->second);
    }
    return -1;
}

std::shared_ptr<Column> Table::get_column(size_t index) const {
    if (index >= columns_.size()) {
        throw std::out_of_range("Column index out of range: " + std::to_string(index));
    }
    return columns_[index];
}

std::shared_ptr<Column> Table::get_column(const std::string& name) const {
    auto it = name_to_index_.find(name);
    if (it == name_to_index_.end()) {
        throw std::invalid_argument("Column not found: " + name);
    }
    return columns_[it->second];
}

void Table::add_column(std::shared_ptr<Column> col) {
    if (!col) {
        throw std::invalid_argument("Cannot add null column to Table");
    }

    if (columns_.empty()) {
        num_rows_ = col->size();
    } else if (col->size() != num_rows_) {
        throw std::invalid_argument("Column '" + col->name() + "' length (" +
                                    std::to_string(col->size()) +
                                    ") does not match table row count (" +
                                    std::to_string(num_rows_) + ")");
    }

    if (has_column(col->name())) {
        size_t idx = name_to_index_[col->name()];
        columns_[idx] = col;
    } else {
        name_to_index_[col->name()] = columns_.size();
        columns_.push_back(col);
    }
}

void Table::set_column(const std::string& name, std::shared_ptr<Column> col) {
    if (!col) {
        throw std::invalid_argument("Cannot set null column");
    }
    col->set_name(name);
    add_column(col);
}

void Table::remove_column(const std::string& name) {
    auto it = name_to_index_.find(name);
    if (it == name_to_index_.end()) {
        throw std::invalid_argument("Column not found: " + name);
    }

    size_t idx = it->second;
    columns_.erase(columns_.begin() + idx);
    rebuild_index();

    if (columns_.empty()) {
        num_rows_ = 0;
    }
}

std::shared_ptr<Table> Table::select(const std::vector<std::string>& col_names) const {
    std::vector<std::shared_ptr<Column>> selected;
    selected.reserve(col_names.size());

    for (const auto& name : col_names) {
        selected.push_back(get_column(name));
    }

    return std::make_shared<Table>(selected);
}

std::shared_ptr<Table> Table::filter(const Column& mask) const {
    if (mask.size() != num_rows_) {
        throw std::invalid_argument("Filter mask size mismatch");
    }

    auto indices = Engine::extract_matching_indices(mask);
    size_t match_count = indices.size();

    if (match_count == 0) {
        std::vector<std::shared_ptr<Column>> empty_cols;
        empty_cols.reserve(columns_.size());
        for (const auto& col : columns_) {
            empty_cols.push_back(relational::take(*col, nullptr, 0));
        }
        return std::make_shared<Table>(empty_cols);
    }

    std::vector<std::shared_ptr<Column>> filtered_cols(columns_.size());

    // Large inputs: gather fixed-width, null-free columns by row ranges on all
    // cores (per-column parallelism alone leaves cores idle for narrow tables).
    if (!AllocationBudget::active() && num_rows_ >= (1u << 20)) {
        struct Plan { const uint8_t* src; uint8_t* dst; size_t width; };
        std::vector<Plan> plans;
        std::vector<size_t> others;
        for (size_t c = 0; c < columns_.size(); ++c) {
            const auto& col = columns_[c];
            size_t width = 0;
            switch (col->type()) {
                case DataType::Float64: case DataType::Int64: case DataType::Timestamp: width = 8; break;
                case DataType::Float32: case DataType::Int32: width = 4; break;
                case DataType::UInt8: case DataType::Bool: width = 1; break;
                default: break;
            }
            if (width == 0 || col->has_nulls() || col->device() != DeviceType::CPU) {
                others.push_back(c);
                continue;
            }
            auto out = Column::create(col->type(), match_count, DeviceType::CPU, col->name());
            plans.push_back({col->data<uint8_t>(), out->data<uint8_t>(), width});
            filtered_cols[c] = out;
        }
        const uint32_t* idx = indices.data();
        auto gather = [&](size_t begin, size_t end) {
            for (const Plan& p : plans) {
                switch (p.width) {
                    case 8: {
                        auto* s = reinterpret_cast<const uint64_t*>(p.src);
                        auto* d = reinterpret_cast<uint64_t*>(p.dst);
                        for (size_t i = begin; i < end; ++i) d[i] = s[idx[i]];
                        break;
                    }
                    case 4: {
                        auto* s = reinterpret_cast<const uint32_t*>(p.src);
                        auto* d = reinterpret_cast<uint32_t*>(p.dst);
                        for (size_t i = begin; i < end; ++i) d[i] = s[idx[i]];
                        break;
                    }
                    default:
                        for (size_t i = begin; i < end; ++i) p.dst[i] = p.src[idx[i]];
                        break;
                }
            }
        };
        const size_t hw = std::max<size_t>(1, std::thread::hardware_concurrency());
        const size_t chunks = std::min<size_t>(hw, 16);
        const size_t step = (match_count + chunks - 1) / chunks;
        std::vector<std::future<void>> tasks;
        for (size_t c = 0; c < chunks; ++c) {
            const size_t b = std::min(match_count, c * step), e = std::min(match_count, b + step);
            if (b < e) tasks.push_back(std::async(std::launch::async, gather, b, e));
        }
        for (size_t c : others) {
            tasks.push_back(std::async(std::launch::async, [&, c]() {
                filtered_cols[c] = Engine::filter_indices(*columns_[c], indices.data(), match_count);
            }));
        }
        for (auto& t : tasks) t.get();
        return std::make_shared<Table>(filtered_cols);
    }

    if (!AllocationBudget::active() && columns_.size() > 1 && num_rows_ >= 50000) {
        std::vector<std::future<void>> futures;
        futures.reserve(columns_.size());
        for (size_t c = 0; c < columns_.size(); ++c) {
            futures.push_back(std::async(std::launch::async, [&, c]() {
                filtered_cols[c] = Engine::filter_indices(*columns_[c], indices.data(), match_count);
            }));
        }
        for (auto& f : futures) {
            f.get();
        }
    } else {
        for (size_t c = 0; c < columns_.size(); ++c) {
            filtered_cols[c] = Engine::filter_indices(*columns_[c], indices.data(), match_count);
        }
    }

    return std::make_shared<Table>(filtered_cols);
}

std::shared_ptr<Table> Table::slice(size_t offset, size_t length) const {
    if (offset > num_rows_) offset = num_rows_;
    if (length > num_rows_ - offset) length = num_rows_ - offset;

    std::vector<std::shared_ptr<Column>> sliced_cols;
    sliced_cols.reserve(columns_.size());

    for (const auto& col : columns_) {
        DataType dt = col->type();
        std::string name = col->name();

        if (dt == DataType::String || dt == DataType::Categorical) {
            std::vector<std::string> strings;
            strings.reserve(length);
            for (size_t i = 0; i < length; ++i) {
                strings.emplace_back(col->get_string(offset + i));
            }
            if (dt == DataType::Categorical) {
                sliced_cols.push_back(Column::from_categorical(strings, col->device(), name));
            } else {
                sliced_cols.push_back(Column::from_strings(strings, col->device(), name));
            }
        } else {
            const size_t width = dt == DataType::Vector ? sizeof(float) * col->dimension() : data_type_size(dt);
            auto out_col = std::make_shared<Column>(dt, length, Buffer::create(length * width, col->device()), nullptr, name);
            if (dt == DataType::Decimal128) out_col->set_decimal_metadata(col->decimal_precision(), col->decimal_scale());
            if (dt == DataType::Vector) out_col->set_dimension(col->dimension());
            if (length > 0 && col->buffer() && col->buffer()->data()) {
                size_t elem_size = width;
                const uint8_t* src = reinterpret_cast<const uint8_t*>(col->buffer()->data()) + offset * elem_size;
                uint8_t* dst = reinterpret_cast<uint8_t*>(out_col->buffer()->data());
                std::memcpy(dst, src, length * elem_size);
            }
            sliced_cols.push_back(out_col);
        }
        if (col->has_nulls()) {
            auto bitmap = nulls::create_null_bitmap(length, true, col->device());
            for (size_t i = 0; i < length; ++i)
                nulls::set_null_bit(bitmap->as<uint8_t>(), i, !nulls::is_null(*col, offset + i));
            sliced_cols.back()->set_null_bitmap(std::move(bitmap));
        }
    }

    return std::make_shared<Table>(sliced_cols);
}

std::string Table::to_string(size_t max_rows) const {
    if (columns_.empty()) {
        return "Empty DataFrame [0 rows x 0 columns]";
    }

    std::ostringstream ss;
    size_t show_rows = std::min(num_rows_, max_rows);

    // Format column headers
    ss << std::setw(6) << "Index" << " | ";
    for (size_t c = 0; c < columns_.size(); ++c) {
        std::string col_display = columns_[c]->name() + " (" + data_type_name(columns_[c]->type()) + ")";
        ss << std::setw(16) << col_display;
        if (c + 1 < columns_.size()) ss << " | ";
    }
    ss << "\n";

    // Divider line
    ss << std::string(6, '-') << "-+-";
    for (size_t c = 0; c < columns_.size(); ++c) {
        ss << std::string(16, '-');
        if (c + 1 < columns_.size()) ss << "-+-";
    }
    ss << "\n";

    // Format rows
    for (size_t r = 0; r < show_rows; ++r) {
        ss << std::setw(6) << r << " | ";
        for (size_t c = 0; c < columns_.size(); ++c) {
            std::ostringstream cell;
            auto col = columns_[c];
            switch (col->type()) {
                case DataType::Float32:
                    cell << col->data<float>()[r];
                    break;
                case DataType::Float64:
                    cell << col->data<double>()[r];
                    break;
                case DataType::Int32:
                    cell << col->data<int32_t>()[r];
                    break;
                case DataType::Int64:
                case DataType::Timestamp:
                    cell << col->data<int64_t>()[r];
                    break;
                case DataType::UInt8:
                    cell << static_cast<int>(col->data<uint8_t>()[r]);
                    break;
                case DataType::Bool:
                    cell << (col->data<uint8_t>()[r] ? "True" : "False");
                    break;
                case DataType::String:
                case DataType::Categorical:
                case DataType::Decimal128:
                    cell << col->get_string(r);
                    break;
                case DataType::Vector:
                    cell << "[vector]";
                    break;
            }
            ss << std::setw(16) << cell.str();
            if (c + 1 < columns_.size()) ss << " | ";
        }
        ss << "\n";
    }

    if (num_rows_ > show_rows) {
        ss << "   ... (" << (num_rows_ - show_rows) << " more rows)\n";
    }

    ss << "\n[" << num_rows_ << " rows x " << columns_.size() << " columns]";
    return ss.str();
}

std::shared_ptr<Table> Table::create(std::vector<std::shared_ptr<Column>> columns) {
    return std::make_shared<Table>(std::move(columns));
}

std::shared_ptr<Table> Table::concat(const std::vector<std::shared_ptr<Table>>& tables) {
    if (tables.empty()) return std::make_shared<Table>();
    if (tables.size() == 1) return tables[0];

    std::vector<std::shared_ptr<Table>> non_empty;
    for (const auto& t : tables) {
        if (t && t->num_rows() > 0) non_empty.push_back(t);
    }
    if (non_empty.empty()) return tables[0];
    if (non_empty.size() == 1) return non_empty[0];

    const auto& base = *non_empty[0];
    size_t num_cols = base.num_columns();
    size_t total_rows = 0;
    for (const auto& t : non_empty) {
        if (t->num_columns() != num_cols) {
            throw std::invalid_argument("Table::concat: all tables must have the same number of columns");
        }
        for (size_t c = 0; c < num_cols; ++c) {
            const auto expected = base.get_column(c), actual = t->get_column(c);
            if (actual->type() != expected->type() || actual->name() != expected->name() ||
                (actual->type() == DataType::Decimal128 &&
                 (actual->decimal_precision() != expected->decimal_precision() || actual->decimal_scale() != expected->decimal_scale())) ||
                (actual->type() == DataType::Vector && actual->dimension() != expected->dimension()))
                throw std::invalid_argument("Table::concat: column schemas must match");
        }
        total_rows += t->num_rows();
    }

    std::vector<std::shared_ptr<Column>> out_cols;
    out_cols.reserve(num_cols);

    for (size_t c = 0; c < num_cols; ++c) {
        auto base_col = base.get_column(c);
        DataType dt = base_col->type();
        std::string name = base_col->name();

        if (dt == DataType::String || dt == DataType::Categorical) {
            std::vector<std::string> all_strings;
            all_strings.reserve(total_rows);
            for (const auto& t : non_empty) {
                auto col = t->get_column(c);
                size_t n = t->num_rows();
                for (size_t i = 0; i < n; ++i) {
                    all_strings.emplace_back(col->get_string(i));
                }
            }
            if (dt == DataType::Categorical) {
                out_cols.push_back(Column::from_categorical(all_strings, base_col->device(), name));
            } else {
                out_cols.push_back(Column::from_strings(all_strings, base_col->device(), name));
            }
        } else {
            size_t elem_size = dt == DataType::Vector ? sizeof(float) * base_col->dimension() : data_type_size(dt);
            auto out_col = std::make_shared<Column>(dt, total_rows,
                Buffer::create(total_rows * elem_size, base_col->device()), nullptr, name);
            if (dt == DataType::Decimal128) out_col->set_decimal_metadata(base_col->decimal_precision(), base_col->decimal_scale());
            if (dt == DataType::Vector) out_col->set_dimension(base_col->dimension());
            uint8_t* dst_ptr = reinterpret_cast<uint8_t*>(out_col->buffer()->data());
            size_t offset = 0;

            for (const auto& t : non_empty) {
                auto col = t->get_column(c);
                size_t byte_count = t->num_rows() * elem_size;
                const uint8_t* src_ptr = reinterpret_cast<const uint8_t*>(col->buffer()->data());
                std::memcpy(dst_ptr + offset, src_ptr, byte_count);
                offset += byte_count;
            }
            out_cols.push_back(out_col);
        }
        const bool has_bitmap = std::any_of(non_empty.begin(), non_empty.end(), [c](const auto& table) {
            return table->get_column(c)->null_bitmap() != nullptr;
        });
        if (has_bitmap) {
            auto bitmap = nulls::create_null_bitmap(total_rows, true, base_col->device());
            size_t offset = 0;
            for (const auto& table : non_empty) {
                const auto column = table->get_column(c);
                for (size_t i = 0; i < column->size(); ++i)
                    nulls::set_null_bit(bitmap->as<uint8_t>(), offset + i, !nulls::is_null(*column, i));
                offset += column->size();
            }
            out_cols.back()->set_null_bitmap(std::move(bitmap));
        }
    }

    return std::make_shared<Table>(out_cols);
}

} // namespace openkl
