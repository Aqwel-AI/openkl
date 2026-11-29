#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include "openkl/analytics/relational.hpp"
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>

namespace openkl {
namespace reshape {

/**
 * Unpivot a DataFrame from wide to long format (melt / unpivot).
 *
 * @param table Source table to unpivot.
 * @param id_vars Column names to use as identifier variables.
 * @param value_vars Column names to unpivot. If empty, uses all columns not in id_vars.
 * @param var_name Name of the variable column in the output. Default: "variable".
 * @param value_name Name of the value column in the output. Default: "value".
 * @return Unpivoted long-form Table.
 */
std::shared_ptr<Table> melt(const Table& table,
                            const std::vector<std::string>& id_vars,
                            const std::vector<std::string>& value_vars = {},
                            const std::string& var_name = "variable",
                            const std::string& value_name = "value");

/**
 * Reshape data into a spreadsheet-style pivot table.
 *
 * @param table Source table.
 * @param index_col Column to use for the pivot table's rows.
 * @param columns_col Column whose distinct values become the new output columns.
 * @param values_col Column to aggregate.
 * @param agg Aggregation function (Mean, Sum, Count, Min, Max). Default: Mean.
 * @param fill_value Value to replace missing combinations with. Default: 0.0.
 * @return Pivoted Table with index_col and one column for each distinct value in columns_col.
 */
std::shared_ptr<Table> pivot_table(const Table& table,
                                   const std::string& index_col,
                                   const std::string& columns_col,
                                   const std::string& values_col,
                                   AggType agg = AggType::Mean,
                                   double fill_value = 0.0);

/**
 * Compute a simple cross tabulation (frequency table) of two columns.
 *
 * @param table Source table.
 * @param index_col Column for row categories.
 * @param columns_col Column for column categories.
 * @param margins If true, adds marginal subtotals (row/col totals).
 * @param margins_name Name of marginal total row/column. Default: "All".
 * @return Contingency Table of counts.
 */
std::shared_ptr<Table> crosstab(const Table& table,
                                const std::string& index_col,
                                const std::string& columns_col,
                                bool margins = false,
                                const std::string& margins_name = "All");

/**
 * Explode a column containing delimited strings or array values into individual rows.
 *
 * @param table Source table.
 * @param column_name Column to explode.
 * @param delimiter Delimiter character for splitting strings (default: ',').
 * @return Table with column expanded vertically and other columns replicated.
 */
std::shared_ptr<Table> explode(const Table& table,
                               const std::string& column_name,
                               char delimiter = ',');

} // namespace reshape
} // namespace openkl
