#pragma once

#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include "openkl/core/types.hpp"
#include <cstdint>
#include <string>
#include <vector>
#include <memory>

namespace openkl {
namespace temporal {

// Civil Date & Time components breakdown
struct DateTimeParts {
    int32_t year = 0;
    int32_t month = 0;        // 1 - 12
    int32_t day = 0;          // 1 - 31
    int32_t hour = 0;         // 0 - 23
    int32_t minute = 0;       // 0 - 59
    int32_t second = 0;       // 0 - 59
    int32_t microsecond = 0;  // 0 - 999999
    int32_t nanosecond = 0;   // 0 - 999999999
    int32_t dayofweek = 0;    // 0 = Monday, 6 = Sunday
    int32_t dayofyear = 0;    // 1 - 366
    int32_t quarter = 0;      // 1 - 4
    bool is_leap_year = false;
};

// Fast O(1) civil date algorithm (Howard Hinnant algorithm)
DateTimeParts parse_epoch_nanos(int64_t epoch_nanos);

// Convert civil date/time components into epoch nanoseconds
int64_t make_epoch_nanos(int32_t year, int32_t month, int32_t day,
                         int32_t hour = 0, int32_t minute = 0, int32_t second = 0,
                         int64_t nanos = 0);

// Parse ISO-8601 string (e.g. "2023-05-14T15:30:00.123456789Z", "2023-05-14 15:30:00", "2023-05-14")
int64_t parse_iso8601(const std::string& str);

// Format epoch nanoseconds to ISO-8601 string ("YYYY-MM-DD HH:MM:SS.nnnnnnnnn" or "YYYY-MM-DD HH:MM:SS")
std::string format_iso8601(int64_t epoch_nanos, bool include_nanos = false);

// Vectorized temporal extractors returning new Column with extracted integer components
std::shared_ptr<Column> extract_year(const Column& col);
std::shared_ptr<Column> extract_month(const Column& col);
std::shared_ptr<Column> extract_day(const Column& col);
std::shared_ptr<Column> extract_hour(const Column& col);
std::shared_ptr<Column> extract_minute(const Column& col);
std::shared_ptr<Column> extract_second(const Column& col);
std::shared_ptr<Column> extract_microsecond(const Column& col);
std::shared_ptr<Column> extract_nanosecond(const Column& col);
std::shared_ptr<Column> extract_dayofweek(const Column& col);
std::shared_ptr<Column> extract_dayofyear(const Column& col);
std::shared_ptr<Column> extract_quarter(const Column& col);
std::shared_ptr<Column> extract_is_leap_year(const Column& col);

// Date truncation and rounding (unit_ns in nanoseconds, e.g. 1s = 1e9, 1min = 60e9, 1h = 3600e9, 1D = 86400e9)
std::shared_ptr<Column> floor_timestamp(const Column& col, int64_t unit_ns);
std::shared_ptr<Column> ceil_timestamp(const Column& col, int64_t unit_ns);
std::shared_ptr<Column> round_timestamp(const Column& col, int64_t unit_ns);

// Parse string column or cast int64 column into a Timestamp[ns] column
std::shared_ptr<Column> to_timestamp_column(const Column& col);

// High-Performance As-of Join (merge_asof)
// Aligns asynchronous time series based on exact or nearest timestamps.
// direction: "backward" (default, right_time <= left_time), "forward" (right_time >= left_time), "nearest"
// tolerance_ns: maximum allowed difference in nanoseconds (-1 for unlimited)
// by_col: optional grouping column for partitioned as-of join (e.g. ticker symbol)
std::shared_ptr<Table> merge_asof(
    const Table& left,
    const Table& right,
    const std::string& on_col,
    const std::string& by_col = "",
    const std::string& direction = "backward",
    int64_t tolerance_ns = -1,
    const std::string& left_suffix = "_x",
    const std::string& right_suffix = "_y"
);

} // namespace temporal
} // namespace openkl
