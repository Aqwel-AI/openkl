#pragma once

#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include "openkl/core/types.hpp"
#include <string>
#include <vector>
#include <memory>

namespace openkl {
namespace categorical {

/**
 * Construct a Categorical Column from a list of strings with optional fixed category dictionary and ordering.
 * If fixed_categories is empty, categories are discovered in order of appearance.
 */
std::shared_ptr<Column> make_categorical(const std::vector<std::string>& strings,
                                         const std::vector<std::string>& fixed_categories = {},
                                         bool ordered = false,
                                         DeviceType device = DeviceType::CPU,
                                         const std::string& name = "");

/**
 * Return an Int32 Column containing the underlying integer codes (-1 for missing/null).
 */
std::shared_ptr<Column> get_codes(const Column& cat_col);

/**
 * Reorder categories in the dictionary and remap the underlying integer codes.
 */
std::shared_ptr<Column> reorder_categories(const Column& cat_col,
                                           const std::vector<std::string>& new_categories,
                                           bool ordered = false);

/**
 * Add new categories to the existing category list. Codes are unchanged.
 */
std::shared_ptr<Column> add_categories(const Column& cat_col,
                                       const std::vector<std::string>& extra_categories);

/**
 * Remove categories from the category list. Any values matching removed categories are set to code -1.
 */
std::shared_ptr<Column> remove_categories(const Column& cat_col,
                                          const std::vector<std::string>& to_remove);

/**
 * Set new categories. Matching categories are remapped, and non-matching categories become code -1.
 */
std::shared_ptr<Column> set_categories(const Column& cat_col,
                                       const std::vector<std::string>& new_categories,
                                       bool ordered = false);

/**
 * High-performance direct array GroupBy aggregation for categorical columns.
 * Bypasses hash tables and Swiss tables by directly indexing an array with categorical codes.
 */
std::shared_ptr<Table> fast_categorical_groupby_sum(const Column& cat_col, const Column& val_col);
std::shared_ptr<Table> fast_categorical_groupby_count(const Column& cat_col);

} // namespace categorical
} // namespace openkl
