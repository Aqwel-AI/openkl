#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include <vector>
#include <string>
#include <memory>
#include <cstdint>
#include <utility>

namespace openkl {

constexpr uint64_t INVALID_INDEX = UINT64_MAX;

enum class AggType {
    Sum,
    Mean,
    Count,
    Min,
    Max,
    Std,
    Var
};

enum class JoinType {
    Inner,
    Left,
    Right,
    Outer,
    Cross,
    Semi,
    Anti
};

namespace relational {

// ==============================================================================
// 1. Gather / Take
// ==============================================================================
/**
 * Gather elements from Column at specified index positions.
 * Supports INVALID_INDEX (UINT64_MAX) to insert NaN / null.
 */
std::shared_ptr<Column> take(const Column& col, const uint64_t* indices, size_t count);

/**
 * Gather rows across all columns of Table.
 */
std::shared_ptr<Table> take(const Table& table, const uint64_t* indices, size_t count);

// ==============================================================================
// 2. Sorting & Permutations
// ==============================================================================
/**
 * Compute index permutation array that sorts a single Column.
 */
std::vector<uint64_t> argsort(const Column& col, bool ascending = true);

/**
 * Compute index permutation array that sorts a Table by multiple columns.
 */
std::vector<uint64_t> argsort(const Table& table,
                              const std::vector<std::string>& by_columns,
                              const std::vector<bool>& ascending);

/**
 * Sort a single Column.
 */
std::shared_ptr<Column> sort(const Column& col, bool ascending = true);

/**
 * Sort a Table by one or more columns.
 */
std::shared_ptr<Table> sort(const Table& table,
                            const std::vector<std::string>& by_columns,
                            const std::vector<bool>& ascending);

// ==============================================================================
// 3. GroupBy & Multi-Column Aggregations
// ==============================================================================
class GroupBy {
public:
    GroupBy(std::shared_ptr<Table> table, std::vector<std::string> by_columns);
    ~GroupBy() = default;

    size_t num_groups() const noexcept { return num_groups_; }
    const std::vector<std::string>& by_columns() const noexcept { return by_columns_; }
    const std::vector<uint64_t>& group_ids() const noexcept { return group_ids_; }
    const std::vector<uint64_t>& group_sizes() const noexcept { return group_sizes_; }

    /**
     * Aggregate specific columns with specified aggregation functions.
     * aggs: list of (column_name, AggType).
     */
    std::shared_ptr<Table> agg(const std::vector<std::pair<std::string, AggType>>& aggs) const;

    // Convenience aggregations for all numeric columns
    std::shared_ptr<Table> sum() const;
    std::shared_ptr<Table> mean() const;
    std::shared_ptr<Table> min() const;
    std::shared_ptr<Table> max() const;
    std::shared_ptr<Table> count() const;
    std::shared_ptr<Table> std() const;
    std::shared_ptr<Table> var() const;

    // Grouped analytical window operations (preserving original table row count & alignment)
    std::shared_ptr<Column> shift(const std::string& col_name, int64_t periods = 1, double fill_value = std::numeric_limits<double>::quiet_NaN()) const;
    std::shared_ptr<Column> diff(const std::string& col_name, int64_t periods = 1) const;
    std::shared_ptr<Column> pct_change(const std::string& col_name, int64_t periods = 1) const;
    std::shared_ptr<Column> cumsum(const std::string& col_name) const;
    std::shared_ptr<Column> cumprod(const std::string& col_name) const;
    std::shared_ptr<Column> cummin(const std::string& col_name) const;
    std::shared_ptr<Column> cummax(const std::string& col_name) const;
    std::shared_ptr<Column> rank(const std::string& col_name, const std::string& method = "average", bool ascending = true) const;
    std::shared_ptr<Column> rolling_mean(const std::string& col_name, size_t window, size_t min_periods = 0) const;
    std::shared_ptr<Column> rolling_sum(const std::string& col_name, size_t window, size_t min_periods = 0) const;
    std::shared_ptr<Column> rolling_min(const std::string& col_name, size_t window, size_t min_periods = 0) const;
    std::shared_ptr<Column> rolling_max(const std::string& col_name, size_t window, size_t min_periods = 0) const;
    std::shared_ptr<Column> rolling_std(const std::string& col_name, size_t window, size_t min_periods = 0, int ddof = 1) const;
    std::shared_ptr<Column> rolling_var(const std::string& col_name, size_t window, size_t min_periods = 0, int ddof = 1) const;

private:
    std::shared_ptr<Table> table_;
    std::vector<std::string> by_columns_;
    size_t num_groups_ = 0;
    std::vector<uint64_t> group_ids_;           // per row: group index [0..num_groups-1]
    std::vector<uint64_t> group_sizes_;         // count of elements in each group
    std::vector<uint64_t> first_row_of_group_;  // first row index of each group
    std::shared_ptr<Table> unique_keys_;        // materialized unique key table

    void compute_groups();
    std::shared_ptr<Table> aggregate_all(AggType type) const;
};

// ==============================================================================
// 4. Relational Joins & Merges (Hash Join)
// ==============================================================================
/**
 * High-performance Hash Join between two Tables.
 * Supports Inner, Left, Right, and Full Outer joins with 1-to-many and many-to-many matching.
 */
std::shared_ptr<Table> merge(const Table& left,
                             const Table& right,
                             const std::string& left_on,
                             const std::string& right_on,
                             JoinType type = JoinType::Inner,
                             const std::string& suffix_left = "_x",
                             const std::string& suffix_right = "_y");

std::shared_ptr<Table> merge(const Table& left,
                             const Table& right,
                             const std::string& on,
                             JoinType type = JoinType::Inner,
                             const std::string& suffix_left = "_x",
                             const std::string& suffix_right = "_y");

} // namespace relational

} // namespace openkl
