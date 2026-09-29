#pragma once

#include "column.hpp"
#include <string>
#include <memory>

namespace openkl {
namespace strings {

/**
 * Compute the byte / character length of each string in the column.
 * Returns an Int32 Column.
 */
std::shared_ptr<Column> str_len(const Column& col);

/**
 * Check whether each string in the column contains the given substring.
 * Returns a Bool Column.
 */
std::shared_ptr<Column> str_contains(const Column& col, const std::string& pattern);

/**
 * Check whether each string in the column starts with the given prefix.
 * Returns a Bool Column.
 */
std::shared_ptr<Column> str_startswith(const Column& col, const std::string& prefix);

/**
 * Check whether each string in the column ends with the given suffix.
 * Returns a Bool Column.
 */
std::shared_ptr<Column> str_endswith(const Column& col, const std::string& suffix);

/**
 * Convert all strings in the column to lowercase.
 * Returns a new DataType::String Column.
 */
std::shared_ptr<Column> str_lower(const Column& col);

/**
 * Convert all strings in the column to uppercase.
 * Returns a new DataType::String Column.
 */
std::shared_ptr<Column> str_upper(const Column& col);

/**
 * Replace occurrences of `from` substring with `to` substring in all strings.
 * Returns a new DataType::String Column.
 */
std::shared_ptr<Column> str_replace(const Column& col, const std::string& from, const std::string& to);

} // namespace strings
} // namespace openkl
