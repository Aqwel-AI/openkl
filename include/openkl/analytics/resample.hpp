#pragma once

#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include "openkl/core/types.hpp"
#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include <utility>

namespace openkl {
namespace resample {

// Hardware-accelerated forward fill
// limit: maximum consecutive nulls/NaNs to fill (-1 for unlimited)
std::shared_ptr<Column> ffill(const Column& col, int64_t limit = -1);

// Hardware-accelerated backward fill
// limit: maximum consecutive nulls/NaNs to fill (-1 for unlimited)
std::shared_ptr<Column> bfill(const Column& col, int64_t limit = -1);

// Linear interpolation across missing / NaN elements
std::shared_ptr<Column> interpolate(const Column& col, const std::string& method = "linear");

// Time-based rolling aggregations with window duration in nanoseconds
std::shared_ptr<Column> rolling_time_mean(const Column& ts_col, const Column& val_col, int64_t window_ns, size_t min_periods = 1);
std::shared_ptr<Column> rolling_time_sum(const Column& ts_col, const Column& val_col, int64_t window_ns, size_t min_periods = 1);
std::shared_ptr<Column> rolling_time_min(const Column& ts_col, const Column& val_col, int64_t window_ns, size_t min_periods = 1);
std::shared_ptr<Column> rolling_time_max(const Column& ts_col, const Column& val_col, int64_t window_ns, size_t min_periods = 1);
std::shared_ptr<Column> rolling_time_std(const Column& ts_col, const Column& val_col, int64_t window_ns, size_t min_periods = 1, int ddof = 1);
std::shared_ptr<Column> rolling_time_var(const Column& ts_col, const Column& val_col, int64_t window_ns, size_t min_periods = 1, int ddof = 1);
std::shared_ptr<Column> rolling_time_count(const Column& ts_col, const Column& val_col, int64_t window_ns, size_t min_periods = 1);

// Financial OHLC (Open, High, Low, Close) resampling
std::shared_ptr<Table> resample_ohlc(const Column& ts_col, const Column& val_col, int64_t rule_ns,
                                    const std::string& closed = "left", const std::string& label = "left");

// General multi-column time-series resampling
// aggs: vector of (column_name, aggregation_function), e.g. ("price", "mean"), ("volume", "sum")
std::shared_ptr<Table> resample_table(const Table& tbl, const std::string& ts_col_name, int64_t rule_ns,
                                      const std::vector<std::pair<std::string, std::string>>& aggs,
                                      const std::string& closed = "left", const std::string& label = "left");

} // namespace resample
} // namespace openkl
