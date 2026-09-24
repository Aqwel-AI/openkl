#include "openkl/table.hpp"
#include "openkl/engine.hpp"
#include <sstream>
#include <iomanip>
#include <algorithm>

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

    std::vector<std::shared_ptr<Column>> filtered_cols;
    filtered_cols.reserve(columns_.size());

    for (const auto& col : columns_) {
        filtered_cols.push_back(Engine::filter(*col, mask));
    }

    return std::make_shared<Table>(filtered_cols);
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
                    cell << col->data<int64_t>()[r];
                    break;
                case DataType::UInt8:
                    cell << static_cast<int>(col->data<uint8_t>()[r]);
                    break;
                case DataType::Bool:
                    cell << (col->data<uint8_t>()[r] ? "True" : "False");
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

} // namespace openkl
