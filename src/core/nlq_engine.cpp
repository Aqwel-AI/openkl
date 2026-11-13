#include "openkl/extensions/nlq_engine.hpp"
#include <algorithm>
#include <cctype>
#include <sstream>
#include <regex>
#include <cmath>

namespace openkl {
namespace nlq {

static std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
    return s;
}

const ColumnSchema* TableSchema::find_column(const std::string& col_name) const {
    std::string lower_target = to_lower(col_name);
    for (const auto& col : columns) {
        if (to_lower(col.name()) == lower_target) {
            return &col;
        }
    }
    // Check without underscores or plural forms
    for (const auto& col : columns) {
        std::string c_lower = to_lower(col.name());
        if (c_lower + "s" == lower_target || lower_target + "s" == c_lower) {
            return &col;
        }
    }
    return nullptr;
}

std::string TableSchema::to_prompt_string() const {
    std::ostringstream oss;
    oss << "Table: " << name << " (" << row_count << " rows)\n";
    oss << "Columns:\n";
    for (const auto& col : columns) {
        oss << "  - " << col.name() << " (" << data_type_name(col.type()) << ")";
        if (!col.description.empty()) {
            oss << ": " << col.description;
        }
        if (col.distinct_count > 0) {
            oss << " [approx " << col.distinct_count << " distinct]";
        }
        oss << "\n";
    }
    return oss.str();
}

void SchemaContext::register_table(const TableSchema& schema) {
    tables_[schema.name] = schema;
}

void SchemaContext::register_table_from_table(const std::string& name, const Table& table) {
    TableSchema schema;
    schema.name = name;
    schema.row_count = table.num_rows();

    for (const auto& col_name : table.column_names()) {
        const auto& col = table.get_column(col_name);
        ColumnSchema cs;
        cs.name = col_name;
        cs.type = col->type();
        cs.distinct_count = std::min(table.num_rows(), static_cast<size_t>(1000));
        schema.columns.push_back(cs);
    }
    tables_[name] = schema;
}

const TableSchema* SchemaContext::get_table(const std::string& name) const {
    auto it = tables_.find(name);
    if (it != tables_.end()) {
        return &it->second;
    }
    return nullptr;
}

std::vector<std::string> SchemaContext::table_names() const {
    std::vector<std::string> names;
    for (const auto& kv : tables_) {
        names.push_back(kv.first);
    }
    return names;
}

std::string SchemaContext::generate_grounded_prompt(const std::string& query) const {
    std::ostringstream oss;
    oss << "-- OpenKL Grounded Text-to-SQL Schema Prompt --\n";
    for (const auto& kv : tables_) {
        oss << kv.second.to_prompt_string() << "\n";
    }
    oss << "Question: " << query << "\n";
    oss << "Generate optimized OpenKL ANSI SQL:\n";
    return oss.str();
}

double NLQTranslator::estimate_plan_cost_ms(const std::string& sql, const TableSchema& schema) const {
    double rows = static_cast<double>(schema.row_count);
    if (rows <= 0) rows = 1000.0;

    // Scan cost: 5.0 GB/s bandwidth assumption
    double scan_cost_ms = (rows * 32.0) / (5.0 * 1e6); // ~ 32 bytes per row

    double filter_factor = 1.0;
    if (sql.find("WHERE") != std::string::npos) {
        filter_factor = 0.2; // 20% selectivity
    }

    double agg_cost_ms = 0.0;
    if (sql.find("GROUP BY") != std::string::npos) {
        agg_cost_ms = (rows * filter_factor * 16.0) / (2.0 * 1e6); // Hash grouping cost
    }

    double sort_cost_ms = 0.0;
    if (sql.find("ORDER BY") != std::string::npos) {
        sort_cost_ms = (rows * filter_factor * std::log2(std::max(2.0, rows * filter_factor))) / 1e6;
    }

    return std::max(0.001, scan_cost_ms + agg_cost_ms + sort_cost_ms);
}

std::string NLQTranslator::explain(const NLQResult& result) const {
    std::ostringstream oss;
    oss << "OpenKL NLQ Execution Plan Explanation:\n";
    oss << "-------------------------------------\n";
    oss << "Original Prompt: \"" << result.raw_query << "\"\n";
    oss << "Generated SQL:   " << result.generated_sql << "\n";
    oss << "Target Table:    " << result.primary_table << "\n";
    oss << "Estimated Cost:  " << result.estimated_cost_ms << " ms\n";
    oss << "Confidence:      " << static_cast<int>(result.confidence_score * 100) << "%\n";
    oss << "Plan Details:    " << result.plan_explanation << "\n";
    return oss.str();
}

NLQResult NLQTranslator::translate(const std::string& prompt, const SchemaContext& context, const std::string& default_table) const {
    NLQResult res;
    res.raw_query = prompt;

    // Determine target table
    std::string table_name = default_table;
    auto t_names = context.table_names();
    if (table_name.empty()) {
        if (!t_names.empty()) {
            table_name = t_names[0];
            // Check if another registered table name appears in prompt
            for (const auto& t : t_names) {
                if (to_lower(prompt).find(to_lower(t)) != std::string::npos) {
                    table_name = t;
                    break;
                }
            }
        } else {
            table_name = "df";
        }
    }
    res.primary_table = table_name;

    const TableSchema* schema = context.get_table(table_name);
    std::string lower_prompt = to_lower(prompt);

    // 1. Detect Top-K / Limit
    int limit_val = 0;
    std::smatch limit_match;
    std::regex top_regex("(?:top|first|limit|highest|bottom|lowest)\\s+(\\d+)", std::regex::icase);
    if (std::regex_search(lower_prompt, limit_match, top_regex)) {
        limit_val = std::stoi(limit_match[1].str());
    }

    bool is_bottom = (lower_prompt.find("bottom") != std::string::npos || lower_prompt.find("lowest") != std::string::npos);

    // 2. Detect Group By
    std::string groupby_col = "";
    std::regex gb_regex("(?:by|per|for each|grouped by)\\s+([a-zA-Z0-9_]+)", std::regex::icase);
    std::smatch gb_match;
    if (std::regex_search(lower_prompt, gb_match, gb_regex)) {
        std::string cand = gb_match[1].str();
        if (schema) {
            const auto* c = schema->find_column(cand);
            if (c) groupby_col = c->name;
        } else {
            groupby_col = cand;
        }
    }

    // 3. Detect Aggregation
    std::string agg_func = "";
    std::string agg_col = "";
    if (lower_prompt.find("average") != std::string::npos || lower_prompt.find("mean") != std::string::npos || lower_prompt.find("avg") != std::string::npos) {
        agg_func = "AVG";
    } else if (lower_prompt.find("sum") != std::string::npos || lower_prompt.find("total") != std::string::npos) {
        agg_func = "SUM";
    } else if (lower_prompt.find("count") != std::string::npos) {
        agg_func = "COUNT";
    } else if (lower_prompt.find("min") != std::string::npos || lower_prompt.find("minimum") != std::string::npos) {
        agg_func = "MIN";
    } else if (lower_prompt.find("max") != std::string::npos || lower_prompt.find("maximum") != std::string::npos) {
        agg_func = "MAX";
    }

    // Find candidate column for aggregation
    if (!agg_func.empty() && agg_func != "COUNT") {
        if (schema) {
            for (const auto& col : schema->columns) {
                if (lower_prompt.find(to_lower(col.name())) != std::string::npos && col.name() != groupby_col) {
                    agg_col = col.name();
                    break;
                }
            }
        }
        if (agg_col.empty() && !groupby_col.empty() && schema) {
            // Pick first numeric column that is not groupby
            for (const auto& col : schema->columns) {
                if (col.name() != groupby_col && (col.type() == DataType::Float32 || col.type() == DataType::Float64 || col.type() == DataType::Int32 || col.type() == DataType::Int64)) {
                    agg_col = col.name();
                    break;
                }
            }
        }
    }

    // 4. Detect Filter / WHERE clause
    std::string where_clause = "";
    std::regex filter_regex("(?:where|filter|with|having)\\s+([a-zA-Z0-9_]+)\\s*(>=|<=|>|<|==|=|!=)\\s*([a-zA-Z0-9_.'\"]+)", std::regex::icase);
    std::smatch f_match;
    if (std::regex_search(lower_prompt, f_match, filter_regex)) {
        std::string f_col = f_match[1].str();
        std::string op = f_match[2].str();
        if (op == "==") op = "=";
        std::string val = f_match[3].str();

        if (schema) {
            const auto* c = schema->find_column(f_col);
            if (c) f_col = c->name;
        }
        where_clause = f_col + " " + op + " " + val;
        res.referenced_columns.push_back(f_col);
    }

    // 5. Detect Order By
    std::string order_col = "";
    std::string order_dir = is_bottom ? "ASC" : "DESC";
    std::regex order_regex("(?:order by|sort by|by)\\s+([a-zA-Z0-9_]+)(?:\\s+(asc|desc))?", std::regex::icase);
    std::smatch o_match;
    if (std::regex_search(lower_prompt, o_match, order_regex)) {
        std::string cand = o_match[1].str();
        if (cand != groupby_col) {
            if (schema) {
                const auto* c = schema->find_column(cand);
                if (c) order_col = c->name;
            } else {
                order_col = cand;
            }
        }
        if (o_match[2].matched) {
            order_dir = to_lower(o_match[2].str()) == "asc" ? "ASC" : "DESC";
        }
    }
    if (order_col.empty() && limit_val > 0) {
        // If Top-K is requested without explicit sort, sort by agg_col or first numeric
        if (!agg_col.empty()) {
            order_col = agg_col;
        } else if (schema) {
            for (const auto& col : schema->columns) {
                if (lower_prompt.find(to_lower(col.name())) != std::string::npos) {
                    order_col = col.name();
                    break;
                }
            }
        }
    }

    // 6. Projections
    std::string select_clause = "";
    if (!groupby_col.empty()) {
        res.referenced_columns.push_back(groupby_col);
        if (!agg_func.empty()) {
            if (agg_func == "COUNT") {
                select_clause = groupby_col + ", COUNT(*) AS count";
            } else {
                std::string target = agg_col.empty() ? "*" : agg_col;
                if (!agg_col.empty()) res.referenced_columns.push_back(agg_col);
                select_clause = groupby_col + ", " + agg_func + "(" + target + ") AS " + to_lower(agg_func) + "_" + target;
            }
        } else {
            select_clause = groupby_col;
        }
    } else if (!agg_func.empty()) {
        if (agg_func == "COUNT") {
            select_clause = "COUNT(*)";
        } else {
            std::string target = agg_col.empty() ? "*" : agg_col;
            if (!agg_col.empty()) res.referenced_columns.push_back(agg_col);
            select_clause = agg_func + "(" + target + ") AS " + to_lower(agg_func) + "_" + target;
        }
    } else {
        // Check for specific requested columns (e.g. "show name, salary")
        std::vector<std::string> proj_cols;
        if (schema) {
            for (const auto& col : schema->columns) {
                if (lower_prompt.find(to_lower(col.name())) != std::string::npos) {
                    proj_cols.push_back(col.name());
                    res.referenced_columns.push_back(col.name());
                }
            }
        }
        if (!proj_cols.empty()) {
            std::ostringstream soss;
            for (size_t i = 0; i < proj_cols.size(); ++i) {
                if (i > 0) soss << ", ";
                soss << proj_cols[i];
            }
            select_clause = soss.str();
        } else {
            select_clause = "*";
        }
    }

    // Build Final SQL
    std::ostringstream sql_oss;
    sql_oss << "SELECT " << select_clause << " FROM " << table_name;
    if (!where_clause.empty()) {
        sql_oss << " WHERE " << where_clause;
    }
    if (!groupby_col.empty()) {
        sql_oss << " GROUP BY " << groupby_col;
    }
    if (!order_col.empty()) {
        sql_oss << " ORDER BY " << order_col << " " << order_dir;
    }
    if (limit_val > 0) {
        sql_oss << " LIMIT " << limit_val;
    }

    res.generated_sql = sql_oss.str();
    res.is_valid = true;
    res.confidence_score = 0.95;

    // Estimate Cost & Plan
    if (schema) {
        res.estimated_cost_ms = estimate_plan_cost_ms(res.generated_sql, *schema);
    } else {
        TableSchema dummy;
        dummy.row_count = 10000;
        res.estimated_cost_ms = estimate_plan_cost_ms(res.generated_sql, dummy);
    }

    std::ostringstream plan_oss;
    plan_oss << "Scan[" << table_name << "]";
    if (!where_clause.empty()) plan_oss << " -> Filter[" << where_clause << "]";
    if (!groupby_col.empty()) plan_oss << " -> HashAggregate[" << groupby_col << "]";
    if (!order_col.empty()) plan_oss << " -> TopK[" << order_col << " " << order_dir << "]";
    res.plan_explanation = plan_oss.str();

    return res;
}

} // namespace nlq
} // namespace openkl
