#pragma once

#include "openkl/core/column.hpp"
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>
#include <stdexcept>

namespace openkl {

class Table {
public:
    Table() = default;
    explicit Table(std::vector<std::shared_ptr<Column>> columns);
    ~Table() = default;

    // Dimensions & Schema
    size_t num_rows() const noexcept { return num_rows_; }
    size_t num_columns() const noexcept { return columns_.size(); }
    bool empty() const noexcept { return num_rows_ == 0 || columns_.empty(); }
    const std::vector<std::shared_ptr<Column>>& columns() const noexcept { return columns_; }

    std::vector<std::string> column_names() const;
    bool has_column(const std::string& name) const;
    int get_column_index(const std::string& name) const;

    std::shared_ptr<Column> get_column(size_t index) const;
    std::shared_ptr<Column> get_column(const std::string& name) const;

    // Column operations with schema validation
    void add_column(std::shared_ptr<Column> col);
    void set_column(const std::string& name, std::shared_ptr<Column> col);
    void remove_column(const std::string& name);

    // Multi-column projection (subset selection)
    std::shared_ptr<Table> select(const std::vector<std::string>& col_names) const;

    // Tabular filtering across all columns
    std::shared_ptr<Table> filter(const Column& mask) const;

    // Slice table along row dimension
    std::shared_ptr<Table> slice(size_t offset, size_t length) const;

    // Formatting
    std::string to_string(size_t max_rows = 10) const;

    // Factory method
    static std::shared_ptr<Table> create(std::vector<std::shared_ptr<Column>> columns = {});

    // Concatenate multiple tables along the row dimension
    static std::shared_ptr<Table> concat(const std::vector<std::shared_ptr<Table>>& tables);

private:
    void rebuild_index();

    std::vector<std::shared_ptr<Column>> columns_;
    std::unordered_map<std::string, size_t> name_to_index_;
    size_t num_rows_ = 0;
};

} // namespace openkl
