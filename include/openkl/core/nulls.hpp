#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include <memory>
#include <string>
#include <vector>

namespace openkl {
namespace nulls {

/**
 * Allocate an Arrow-compliant bit-packed validity bitmap.
 * 1 bit per row: 1 = valid, 0 = null.
 */
std::shared_ptr<Buffer> create_null_bitmap(size_t length, bool all_valid = true, DeviceType device = DeviceType::CPU);

/**
 * Set bit at index in validity bitmap.
 */
void set_null_bit(uint8_t* bitmap, size_t index, bool is_valid);

/**
 * Check bit at index in validity bitmap. True if valid (non-null), false if null.
 */
bool get_null_bit(const uint8_t* bitmap, size_t index);

/**
 * Check if element at index is null (either via null bitmap or NaN for float/double).
 */
bool is_null(const Column& col, size_t index);

/**
 * Return a UInt8 boolean mask Column: 1 if null, 0 if valid.
 */
std::shared_ptr<Column> is_null(const Column& col);

/**
 * Return a UInt8 boolean mask Column: 1 if valid, 0 if null.
 */
std::shared_ptr<Column> is_not_null(const Column& col);

/**
 * Count total number of null values in the column.
 */
size_t null_count(const Column& col);

/**
 * Fill nulls with scalar numeric value.
 */
std::shared_ptr<Column> fill_null_scalar(const Column& col, double value);

/**
 * Fill nulls with string value for string/categorical columns.
 */
std::shared_ptr<Column> fill_null_string(const Column& col, const std::string& value);

/**
 * Fill nulls with strategy: "forward" ("ffill"), "backward" ("bfill"), "mean", "min", "max", "zero".
 */
std::shared_ptr<Column> fill_null_strategy(const Column& col, const std::string& strategy);

/**
 * Drop all null rows from a single column.
 */
std::shared_ptr<Column> drop_nulls(const Column& col);

/**
 * Drop rows from a Table where any specified subset column has a null value.
 * If subset is empty, checks across all columns.
 */
std::shared_ptr<Table> drop_nulls(const Table& tbl, const std::vector<std::string>& subset = {});

/**
 * Apply boolean mask to column: where mask == 1, mark element as null.
 */
std::shared_ptr<Column> set_null_mask(const Column& col, const Column& mask);

} // namespace nulls
} // namespace openkl
