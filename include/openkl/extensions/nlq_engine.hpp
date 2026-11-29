#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/table.hpp"
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>

namespace openkl {
namespace nlq {

struct ColumnSchema {
    std::string name;
    DataType type;
    std::string description;
    double min_val = 0.0;
    double max_val = 0.0;
    size_t distinct_count = 0;
};

struct TableSchema {
    std::string name;
    std::vector<ColumnSchema> columns;
    size_t row_count = 0;

    const ColumnSchema* find_column(const std::string& col_name) const;
    std::string to_prompt_string() const;
};

class SchemaContext {
public:
    SchemaContext() = default;

    void register_table(const TableSchema& schema);
    void register_table_from_table(const std::string& name, const Table& table);
    const TableSchema* get_table(const std::string& name) const;
    std::vector<std::string> table_names() const;

    std::string generate_grounded_prompt(const std::string& query) const;

private:
    std::unordered_map<std::string, TableSchema> tables_;
};

struct NLQResult {
    std::string raw_query;
    std::string generated_sql;
    std::string primary_table;
    std::vector<std::string> referenced_columns;
    std::string plan_explanation;
    double estimated_cost_ms = 0.0;
    double confidence_score = 1.0;
    bool is_valid = false;
    std::string error_message;
};

class NLQTranslator {
public:
    NLQTranslator() = default;

    NLQResult translate(const std::string& prompt, const SchemaContext& context, const std::string& default_table = "") const;

    double estimate_plan_cost_ms(const std::string& sql, const TableSchema& schema) const;

    std::string explain(const NLQResult& result) const;
};

class NLQEngine {
public:
    static NLQEngine& instance() {
        static NLQEngine eng;
        return eng;
    }

    NLQResult query(const std::string& prompt, const SchemaContext& context, const std::string& default_table = "") const {
        return translator_.translate(prompt, context, default_table);
    }

private:
    NLQTranslator translator_;
};

} // namespace nlq
} // namespace openkl
