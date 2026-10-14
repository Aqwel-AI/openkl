#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include "openkl/analytics/relational.hpp"
#include <string>
#include <vector>
#include <memory>

namespace openkl {
namespace join {

/**
 * Advanced As-of Join aligning continuous numeric or timestamp series.
 * - direction: "backward", "forward", or "nearest"
 * - tolerance: <= 0 for unlimited, otherwise maximum distance |left - right| <= tolerance
 * - allow_exact_matches: if false, strict inequality (< or >) or unequal (!=) is enforced
 * - by_cols: list of partition columns for independent group matching
 */
std::shared_ptr<Table> join_asof(
    const Table& left,
    const Table& right,
    const std::string& on_col,
    const std::vector<std::string>& by_cols = {},
    const std::string& direction = "backward",
    double tolerance = -1.0,
    bool allow_exact_matches = true,
    const std::string& suffix_left = "_x",
    const std::string& suffix_right = "_y"
);

/**
 * Cross Join: Cartesian product between two Tables.
 * Produces left.num_rows() * right.num_rows() rows.
 */
std::shared_ptr<Table> cross_join(
    const Table& left,
    const Table& right,
    const std::string& suffix_left = "_x",
    const std::string& suffix_right = "_y"
);

/**
 * Semi Join: Filters rows from left table where a matching key exists in right table.
 * Returns only columns from left table without row duplication.
 */
std::shared_ptr<Table> semi_join(
    const Table& left,
    const Table& right,
    const std::string& left_on,
    const std::string& right_on
);

/**
 * Anti Join: Filters rows from left table where NO matching key exists in right table.
 * Returns only columns from left table without row duplication.
 */
std::shared_ptr<Table> anti_join(
    const Table& left,
    const Table& right,
    const std::string& left_on,
    const std::string& right_on
);

/**
 * Sorted Merge Join: Two-pointer merge on pre-sorted tables.
 * Eliminates hash table allocations and memory overhead.
 * Supports Inner, Left, Right, Outer, Semi, Anti.
 */
std::shared_ptr<Table> merge_sorted(
    const Table& left,
    const Table& right,
    const std::string& left_on,
    const std::string& right_on,
    JoinType type = JoinType::Inner,
    const std::string& suffix_left = "_x",
    const std::string& suffix_right = "_y"
);

} // namespace join
} // namespace openkl
