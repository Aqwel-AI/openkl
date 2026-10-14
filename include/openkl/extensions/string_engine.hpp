#pragma once

#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include "openkl/core/nested.hpp"
#include <string>
#include <vector>
#include <memory>

namespace openkl {
namespace strings {

/**
 * Compute the byte / character length of each string in the column.
 * Returns an Int32 Column.
 */
std::shared_ptr<Column> str_len(const Column& col);

/**
 * Check whether each string in the column contains the given substring or regex pattern.
 * Returns a Bool Column.
 */
std::shared_ptr<Column> str_contains(const Column& col, const std::string& pattern, bool is_regex = false);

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

// ==============================================================================
// Phase 51: Advanced Vectorized Regex & Polars/Pandas String Parity
// ==============================================================================

/**
 * Regular expression extraction of a specific capture group (default group 1, or group 0 for whole match).
 * If no match, returns empty string "".
 */
std::shared_ptr<Column> str_extract(const Column& col, const std::string& regex_pat, int group_index = 1);

/**
 * Extract all regex matches per row into a ListColumn of strings.
 */
std::shared_ptr<nested::ListColumn> str_extract_all(const Column& col, const std::string& regex_pat);

/**
 * Extract multiple named capture groups into an OpenKL Table with named string columns.
 */
std::shared_ptr<Table> str_extract_groups(const Column& col, const std::string& regex_pat, const std::vector<std::string>& group_names);

/**
 * Replace all regex matches with a replacement string (supporting regex backreferences).
 */
std::shared_ptr<Column> str_replace_all_regex(const Column& col, const std::string& regex_pat, const std::string& replacement);

/**
 * Split each string by delimiter into a ListColumn of strings.
 */
std::shared_ptr<nested::ListColumn> str_split(const Column& col, const std::string& delimiter);

/**
 * Split each string and expand into a rectangular Table of string columns.
 * Padded with empty strings if a row has fewer tokens.
 */
std::shared_ptr<Table> str_split_expand(const Column& col, const std::string& delimiter, int max_splits = -1);

/**
 * Substring slicing supporting positive/negative start offsets and length.
 */
std::shared_ptr<Column> str_slice(const Column& col, int64_t offset, int64_t length);

/**
 * Strip leading and trailing characters.
 */
std::shared_ptr<Column> str_strip(const Column& col, const std::string& chars = " \t\r\n");

/**
 * Strip leading characters.
 */
std::shared_ptr<Column> str_lstrip(const Column& col, const std::string& chars = " \t\r\n");

/**
 * Strip trailing characters.
 */
std::shared_ptr<Column> str_rstrip(const Column& col, const std::string& chars = " \t\r\n");

/**
 * Left-pad strings to target length with fill_char.
 */
std::shared_ptr<Column> str_pad_start(const Column& col, size_t target_len, char fill_char = ' ');

/**
 * Right-pad strings to target length with fill_char.
 */
std::shared_ptr<Column> str_pad_end(const Column& col, size_t target_len, char fill_char = ' ');

/**
 * Pad numeric strings with zeros on the left, handling leading sign (+/-).
 */
std::shared_ptr<Column> str_zfill(const Column& col, size_t width);

/**
 * Count non-overlapping occurrences of pattern or regex in each row string.
 * Returns an Int32 Column.
 */
std::shared_ptr<Column> str_count_matches(const Column& col, const std::string& pattern, bool is_regex = false);

} // namespace strings
} // namespace openkl
