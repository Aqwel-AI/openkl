#pragma once

#include "openkl/core/types.hpp"
#include "openkl/core/column.hpp"
#include "openkl/core/table.hpp"
#include <memory>
#include <string>
#include <vector>
#include <limits>
#include <cmath>

namespace openkl {
namespace window {

enum class RankMethod {
    Average,
    Min,
    Max,
    Dense,
    First
};

/**
 * Shift elements of a column by a specified number of periods.
 * Positive periods shift down (lag); negative periods shift up (lead).
 * Out-of-bounds positions are filled with fill_value (default NaN).
 */
std::shared_ptr<Column> shift(const Column& col, int64_t periods, double fill_value = std::numeric_limits<double>::quiet_NaN());

/**
 * 1st discrete difference of elements: x[i] - x[i - periods].
 */
std::shared_ptr<Column> diff(const Column& col, int64_t periods = 1);

/**
 * Percentage change between current and a prior element: (x[i] - x[i-periods]) / x[i-periods].
 */
std::shared_ptr<Column> pct_change(const Column& col, int64_t periods = 1);

/**
 * Compute numerical ranks with ties broken according to method.
 */
std::shared_ptr<Column> rank(const Column& col, RankMethod method = RankMethod::Average, bool ascending = true);

/**
 * Rolling window aggregations with sliding window size and min_periods threshold.
 */
std::shared_ptr<Column> rolling_sum(const Column& col, size_t window, size_t min_periods = 0);
std::shared_ptr<Column> rolling_mean(const Column& col, size_t window, size_t min_periods = 0);
std::shared_ptr<Column> rolling_min(const Column& col, size_t window, size_t min_periods = 0);
std::shared_ptr<Column> rolling_max(const Column& col, size_t window, size_t min_periods = 0);
std::shared_ptr<Column> rolling_var(const Column& col, size_t window, size_t min_periods = 0, int ddof = 1);
std::shared_ptr<Column> rolling_std(const Column& col, size_t window, size_t min_periods = 0, int ddof = 1);

/**
 * Cumulative aggregations.
 */
std::shared_ptr<Column> cumsum(const Column& col);
std::shared_ptr<Column> cumprod(const Column& col);
std::shared_ptr<Column> cummin(const Column& col);
std::shared_ptr<Column> cummax(const Column& col);

/**
 * Exponential Weighted Moving (EWM) aggregations.
 */
std::shared_ptr<Column> ewm_mean(const Column& col, double alpha, bool adjust = true, size_t min_periods = 0, bool ignore_na = false);
std::shared_ptr<Column> ewm_var(const Column& col, double alpha, bool adjust = true, bool bias = false, size_t min_periods = 0, bool ignore_na = false);
std::shared_ptr<Column> ewm_std(const Column& col, double alpha, bool adjust = true, bool bias = false, size_t min_periods = 0, bool ignore_na = false);

/**
 * Exact column quantile and sliding rolling quantiles.
 */
double quantile(const Column& col, double q, const std::string& interpolation = "linear");
std::shared_ptr<Column> rolling_quantile(const Column& col, size_t window, double quantile, size_t min_periods = 0, const std::string& interpolation = "linear");

} // namespace window
} // namespace openkl
