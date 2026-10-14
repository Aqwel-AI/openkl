#pragma once

#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include "openkl/core/types.hpp"
#include <memory>
#include <string>
#include <vector>
#include <unordered_map>

namespace openkl {
namespace nested {

/**
 * Arrow-native ListColumn with contiguous child values and uint32 offsets.
 */
class ListColumn {
public:
    ListColumn(const std::string& name,
               std::vector<uint32_t> offsets,
               std::shared_ptr<Column> values);

    ~ListColumn() = default;

    const std::string& name() const noexcept { return name_; }
    void set_name(const std::string& name) { name_ = name; }

    size_t size() const noexcept { return offsets_.empty() ? 0 : offsets_.size() - 1; }
    const std::vector<uint32_t>& offsets() const noexcept { return offsets_; }
    std::shared_ptr<Column> values() const noexcept { return values_; }

    // Factory methods
    static std::shared_ptr<ListColumn> from_int64s(const std::string& name, const std::vector<std::vector<int64_t>>& data);
    static std::shared_ptr<ListColumn> from_doubles(const std::string& name, const std::vector<std::vector<double>>& data);
    static std::shared_ptr<ListColumn> from_strings(const std::string& name, const std::vector<std::vector<std::string>>& data);

    // List operations & expressions
    std::shared_ptr<Column> lengths() const;
    std::shared_ptr<Column> get(int64_t index) const;
    std::shared_ptr<Column> contains_int(int64_t target) const;
    std::shared_ptr<Column> contains_double(double target) const;
    std::shared_ptr<Column> contains_string(const std::string& target) const;
    std::shared_ptr<ListColumn> slice(int64_t offset, int64_t length) const;

    // Numeric Aggregations
    std::shared_ptr<Column> sum() const;
    std::shared_ptr<Column> mean() const;
    std::shared_ptr<Column> min() const;
    std::shared_ptr<Column> max() const;

    // Element extraction
    std::vector<std::string> get_as_strings(size_t row) const;
    std::string to_string(size_t max_rows = 10) const;

private:
    std::string name_;
    std::vector<uint32_t> offsets_;
    std::shared_ptr<Column> values_;
};

/**
 * Arrow-native StructColumn with ordered named field columns.
 */
class StructColumn {
public:
    StructColumn(const std::string& name, std::vector<std::shared_ptr<Column>> fields);
    ~StructColumn() = default;

    const std::string& name() const noexcept { return name_; }
    void set_name(const std::string& name) { name_ = name; }

    size_t size() const noexcept;
    size_t num_fields() const noexcept { return fields_.size(); }
    const std::vector<std::shared_ptr<Column>>& fields() const noexcept { return fields_; }
    std::vector<std::string> field_names() const;

    std::shared_ptr<Column> field(const std::string& field_name) const;
    std::shared_ptr<Column> field(size_t idx) const;
    bool has_field(const std::string& field_name) const;

    std::shared_ptr<Table> unnest(const std::string& prefix = "") const;
    std::string to_string(size_t max_rows = 10) const;

private:
    std::string name_;
    std::vector<std::shared_ptr<Column>> fields_;
    std::unordered_map<std::string, size_t> field_map_;
};

/**
 * Engine for parsing semi-structured JSON and unnesting complex data structures.
 */
class NestedEngine {
public:
    /**
     * Parse newline-delimited JSON (NDJSON) or JSON Array directly into an OpenKL Table.
     */
    static std::shared_ptr<Table> parse_ndjson(const std::string& json_text);

    /**
     * Read a JSON / NDJSON file from disk.
     */
    static std::shared_ptr<Table> read_json_file(const std::string& filepath);

    /**
     * Unnest a Struct column within a Table, expanding its fields as top-level columns.
     */
    static std::shared_ptr<Table> unnest_struct(const Table& table,
                                                const StructColumn& struct_col,
                                                const std::string& prefix = "");
};

} // namespace nested
} // namespace openkl
