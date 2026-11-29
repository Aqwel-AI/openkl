#include "openkl/analytics/resample.hpp"
#include "openkl/extensions/string_engine.hpp"
#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

namespace openkl {
namespace resample {

// ==============================================================================
// 1. Forward Fill (ffill)
// ==============================================================================

template <typename T>
static std::shared_ptr<Column> execute_ffill_numeric(const Column& col, int64_t limit) {
    size_t n = col.size();
    auto out = Column::create(col.type(), n, col.device(), col.name());
    if (n == 0) return out;

    const T* src = col.data<T>();
    T* dst = out->data<T>();

    T last_val{};
    bool has_val = false;
    int64_t filled_count = 0;

    for (size_t i = 0; i < n; ++i) {
        bool is_missing = false;
        if constexpr (std::is_floating_point_v<T>) {
            is_missing = std::isnan(src[i]);
        }

        if (!is_missing) {
            dst[i] = src[i];
            last_val = src[i];
            has_val = true;
            filled_count = 0;
        } else {
            if (has_val && (limit < 0 || filled_count < limit)) {
                dst[i] = last_val;
                filled_count++;
            } else {
                dst[i] = src[i];
            }
        }
    }
    return out;
}

std::shared_ptr<Column> ffill(const Column& col, int64_t limit) {
    switch (col.type()) {
        case DataType::Float32:
            return execute_ffill_numeric<float>(col, limit);
        case DataType::Float64:
            return execute_ffill_numeric<double>(col, limit);
        case DataType::Int32:
            return execute_ffill_numeric<int32_t>(col, limit);
        case DataType::Int64:
        case DataType::Timestamp:
            return execute_ffill_numeric<int64_t>(col, limit);
        case DataType::UInt8:
        case DataType::Bool:
            return execute_ffill_numeric<uint8_t>(col, limit);
        case DataType::String: {
            size_t n = col.size();
            std::vector<std::string> strs(n);
            std::string last_val = "";
            bool has_val = false;
            int64_t filled_count = 0;

            for (size_t i = 0; i < n; ++i) {
                std::string s(col.get_string(i));
                bool is_missing = s.empty() || s == "NaN" || s == "null";
                if (!is_missing) {
                    strs[i] = s;
                    last_val = s;
                    has_val = true;
                    filled_count = 0;
                } else {
                    if (has_val && (limit < 0 || filled_count < limit)) {
                        strs[i] = last_val;
                        filled_count++;
                    } else {
                        strs[i] = s;
                    }
                }
            }
            return Column::from_strings(strs, col.device(), col.name());
        }
        default:
            throw std::runtime_error("ffill is not supported on this column type");
    }
}

// ==============================================================================
// 2. Backward Fill (bfill)
// ==============================================================================

template <typename T>
static std::shared_ptr<Column> execute_bfill_numeric(const Column& col, int64_t limit) {
    size_t n = col.size();
    auto out = Column::create(col.type(), n, col.device(), col.name());
    if (n == 0) return out;

    const T* src = col.data<T>();
    T* dst = out->data<T>();

    T last_val{};
    bool has_val = false;
    int64_t filled_count = 0;

    for (int64_t i = static_cast<int64_t>(n) - 1; i >= 0; --i) {
        bool is_missing = false;
        if constexpr (std::is_floating_point_v<T>) {
            is_missing = std::isnan(src[i]);
        }

        if (!is_missing) {
            dst[i] = src[i];
            last_val = src[i];
            has_val = true;
            filled_count = 0;
        } else {
            if (has_val && (limit < 0 || filled_count < limit)) {
                dst[i] = last_val;
                filled_count++;
            } else {
                dst[i] = src[i];
            }
        }
    }
    return out;
}

std::shared_ptr<Column> bfill(const Column& col, int64_t limit) {
    switch (col.type()) {
        case DataType::Float32:
            return execute_bfill_numeric<float>(col, limit);
        case DataType::Float64:
            return execute_bfill_numeric<double>(col, limit);
        case DataType::Int32:
            return execute_bfill_numeric<int32_t>(col, limit);
        case DataType::Int64:
        case DataType::Timestamp:
            return execute_bfill_numeric<int64_t>(col, limit);
        case DataType::UInt8:
        case DataType::Bool:
            return execute_bfill_numeric<uint8_t>(col, limit);
        case DataType::String: {
            size_t n = col.size();
            std::vector<std::string> strs(n);
            std::string last_val = "";
            bool has_val = false;
            int64_t filled_count = 0;

            for (int64_t i = static_cast<int64_t>(n) - 1; i >= 0; --i) {
                std::string s(col.get_string(static_cast<size_t>(i)));
                bool is_missing = s.empty() || s == "NaN" || s == "null";
                if (!is_missing) {
                    strs[i] = s;
                    last_val = s;
                    has_val = true;
                    filled_count = 0;
                } else {
                    if (has_val && (limit < 0 || filled_count < limit)) {
                        strs[i] = last_val;
                        filled_count++;
                    } else {
                        strs[i] = s;
                    }
                }
            }
            return Column::from_strings(strs, col.device(), col.name());
        }
        default:
            throw std::runtime_error("bfill is not supported on this column type");
    }
}

// ==============================================================================
// 3. Linear Interpolation (interpolate)
// ==============================================================================

template <typename T>
static std::shared_ptr<Column> execute_interpolate_numeric(const Column& col) {
    size_t n = col.size();
    auto out = Column::create(col.type(), n, col.device(), col.name());
    if (n == 0) return out;

    const T* src = col.data<T>();
    T* dst = out->data<T>();

    size_t i = 0;
    while (i < n) {
        if (!std::isnan(src[i])) {
            dst[i] = src[i];
            i++;
        } else {
            size_t start = i;
            while (i < n && std::isnan(src[i])) {
                i++;
            }
            size_t end = i;

            bool has_left = (start > 0);
            bool has_right = (end < n);

            if (has_left && has_right) {
                T y0 = src[start - 1];
                T y1 = src[end];
                double x0 = static_cast<double>(start - 1);
                double x1 = static_cast<double>(end);
                double dx = x1 - x0;

                for (size_t k = start; k < end; ++k) {
                    double t = (static_cast<double>(k) - x0) / dx;
                    dst[k] = static_cast<T>(static_cast<double>(y0) + static_cast<double>(y1 - y0) * t);
                }
            } else {
                for (size_t k = start; k < end; ++k) {
                    dst[k] = std::numeric_limits<T>::quiet_NaN();
                }
            }
        }
    }
    return out;
}

std::shared_ptr<Column> interpolate(const Column& col, const std::string& method) {
    if (method != "linear") {
        throw std::runtime_error("interpolate currently supports 'linear' method");
    }

    if (col.type() == DataType::Float32) {
        return execute_interpolate_numeric<float>(col);
    } else if (col.type() == DataType::Float64) {
        return execute_interpolate_numeric<double>(col);
    } else if (col.type() == DataType::Int32 || col.type() == DataType::Int64 ||
               col.type() == DataType::UInt8 || col.type() == DataType::Bool) {
        // Cast integer to float64, then interpolate
        size_t n = col.size();
        auto float_col = Column::create(DataType::Float64, n, col.device(), col.name());
        double* fdst = float_col->data<double>();
        if (col.type() == DataType::Int32) {
            const int32_t* isrc = col.data<int32_t>();
            for (size_t i = 0; i < n; ++i) fdst[i] = static_cast<double>(isrc[i]);
        } else if (col.type() == DataType::Int64) {
            const int64_t* isrc = col.data<int64_t>();
            for (size_t i = 0; i < n; ++i) fdst[i] = static_cast<double>(isrc[i]);
        } else {
            const uint8_t* isrc = col.data<uint8_t>();
            for (size_t i = 0; i < n; ++i) fdst[i] = static_cast<double>(isrc[i]);
        }
        return execute_interpolate_numeric<double>(*float_col);
    } else {
        throw std::runtime_error("interpolate is only supported on numeric columns");
    }
}

// ==============================================================================
// 4. Rolling Time Windows
// ==============================================================================

static const int64_t* get_timestamp_ptr(const Column& ts_col) {
    if (ts_col.type() != DataType::Timestamp && ts_col.type() != DataType::Int64) {
        throw std::runtime_error("ts_col must be Timestamp or Int64 column representing epoch nanoseconds");
    }
    return ts_col.data<int64_t>();
}

std::shared_ptr<Column> rolling_time_mean(const Column& ts_col, const Column& val_col, int64_t window_ns, size_t min_periods) {
    size_t n = ts_col.size();
    if (val_col.size() != n) throw std::runtime_error("ts_col and val_col must have the same size");
    auto out = Column::create(DataType::Float64, n, val_col.device(), val_col.name());
    if (n == 0) return out;

    const int64_t* ts = get_timestamp_ptr(ts_col);
    double* dst = out->data<double>();

    auto compute = [&](auto tag) {
        using T = decltype(tag);
        const T* vals = val_col.data<T>();

        size_t left = 0;
        double running_sum = 0.0;
        size_t valid_count = 0;

        for (size_t i = 0; i < n; ++i) {
            // Add right element
            double v = static_cast<double>(vals[i]);
            bool v_valid = !std::isnan(v);
            if (v_valid) {
                running_sum += v;
                valid_count++;
            }

            // Slide left boundary: keep ts[j] > ts[i] - window_ns
            while (left <= i && (ts[i] - ts[left] >= window_ns)) {
                double left_v = static_cast<double>(vals[left]);
                if (!std::isnan(left_v)) {
                    running_sum -= left_v;
                    valid_count--;
                }
                left++;
            }

            if (valid_count >= min_periods && valid_count > 0) {
                dst[i] = running_sum / static_cast<double>(valid_count);
            } else {
                dst[i] = std::numeric_limits<double>::quiet_NaN();
            }
        }
    };

    if (val_col.type() == DataType::Float32) compute(float{});
    else if (val_col.type() == DataType::Float64) compute(double{});
    else if (val_col.type() == DataType::Int32) compute(int32_t{});
    else if (val_col.type() == DataType::Int64) compute(int64_t{});
    else throw std::runtime_error("rolling_time_mean requires numeric val_col");

    return out;
}

std::shared_ptr<Column> rolling_time_sum(const Column& ts_col, const Column& val_col, int64_t window_ns, size_t min_periods) {
    size_t n = ts_col.size();
    if (val_col.size() != n) throw std::runtime_error("ts_col and val_col must have the same size");
    auto out = Column::create(DataType::Float64, n, val_col.device(), val_col.name());
    if (n == 0) return out;

    const int64_t* ts = get_timestamp_ptr(ts_col);
    double* dst = out->data<double>();

    auto compute = [&](auto tag) {
        using T = decltype(tag);
        const T* vals = val_col.data<T>();

        size_t left = 0;
        double running_sum = 0.0;
        size_t valid_count = 0;

        for (size_t i = 0; i < n; ++i) {
            double v = static_cast<double>(vals[i]);
            if (!std::isnan(v)) {
                running_sum += v;
                valid_count++;
            }

            while (left <= i && (ts[i] - ts[left] >= window_ns)) {
                double left_v = static_cast<double>(vals[left]);
                if (!std::isnan(left_v)) {
                    running_sum -= left_v;
                    valid_count--;
                }
                left++;
            }

            if (valid_count >= min_periods) {
                dst[i] = running_sum;
            } else {
                dst[i] = std::numeric_limits<double>::quiet_NaN();
            }
        }
    };

    if (val_col.type() == DataType::Float32) compute(float{});
    else if (val_col.type() == DataType::Float64) compute(double{});
    else if (val_col.type() == DataType::Int32) compute(int32_t{});
    else if (val_col.type() == DataType::Int64) compute(int64_t{});
    else throw std::runtime_error("rolling_time_sum requires numeric val_col");

    return out;
}

std::shared_ptr<Column> rolling_time_min(const Column& ts_col, const Column& val_col, int64_t window_ns, size_t min_periods) {
    size_t n = ts_col.size();
    if (val_col.size() != n) throw std::runtime_error("ts_col and val_col must have the same size");
    auto out = Column::create(DataType::Float64, n, val_col.device(), val_col.name());
    if (n == 0) return out;

    const int64_t* ts = get_timestamp_ptr(ts_col);
    double* dst = out->data<double>();

    auto compute = [&](auto tag) {
        using T = decltype(tag);
        const T* vals = val_col.data<T>();
        // Monotonic deque: store (index, value)
        std::deque<std::pair<size_t, double>> dq;
        size_t left = 0;
        size_t valid_count = 0;

        for (size_t i = 0; i < n; ++i) {
            double v = static_cast<double>(vals[i]);
            if (!std::isnan(v)) {
                valid_count++;
                while (!dq.empty() && dq.back().second >= v) {
                    dq.pop_back();
                }
                dq.emplace_back(i, v);
            }

            while (left <= i && (ts[i] - ts[left] >= window_ns)) {
                double left_v = static_cast<double>(vals[left]);
                if (!std::isnan(left_v)) {
                    valid_count--;
                    if (!dq.empty() && dq.front().first == left) {
                        dq.pop_front();
                    }
                }
                left++;
            }

            if (valid_count >= min_periods && !dq.empty()) {
                dst[i] = dq.front().second;
            } else {
                dst[i] = std::numeric_limits<double>::quiet_NaN();
            }
        }
    };

    if (val_col.type() == DataType::Float32) compute(float{});
    else if (val_col.type() == DataType::Float64) compute(double{});
    else if (val_col.type() == DataType::Int32) compute(int32_t{});
    else if (val_col.type() == DataType::Int64) compute(int64_t{});
    else throw std::runtime_error("rolling_time_min requires numeric val_col");

    return out;
}

std::shared_ptr<Column> rolling_time_max(const Column& ts_col, const Column& val_col, int64_t window_ns, size_t min_periods) {
    size_t n = ts_col.size();
    if (val_col.size() != n) throw std::runtime_error("ts_col and val_col must have the same size");
    auto out = Column::create(DataType::Float64, n, val_col.device(), val_col.name());
    if (n == 0) return out;

    const int64_t* ts = get_timestamp_ptr(ts_col);
    double* dst = out->data<double>();

    auto compute = [&](auto tag) {
        using T = decltype(tag);
        const T* vals = val_col.data<T>();
        std::deque<std::pair<size_t, double>> dq;
        size_t left = 0;
        size_t valid_count = 0;

        for (size_t i = 0; i < n; ++i) {
            double v = static_cast<double>(vals[i]);
            if (!std::isnan(v)) {
                valid_count++;
                while (!dq.empty() && dq.back().second <= v) {
                    dq.pop_back();
                }
                dq.emplace_back(i, v);
            }

            while (left <= i && (ts[i] - ts[left] >= window_ns)) {
                double left_v = static_cast<double>(vals[left]);
                if (!std::isnan(left_v)) {
                    valid_count--;
                    if (!dq.empty() && dq.front().first == left) {
                        dq.pop_front();
                    }
                }
                left++;
            }

            if (valid_count >= min_periods && !dq.empty()) {
                dst[i] = dq.front().second;
            } else {
                dst[i] = std::numeric_limits<double>::quiet_NaN();
            }
        }
    };

    if (val_col.type() == DataType::Float32) compute(float{});
    else if (val_col.type() == DataType::Float64) compute(double{});
    else if (val_col.type() == DataType::Int32) compute(int32_t{});
    else if (val_col.type() == DataType::Int64) compute(int64_t{});
    else throw std::runtime_error("rolling_time_max requires numeric val_col");

    return out;
}

std::shared_ptr<Column> rolling_time_std(const Column& ts_col, const Column& val_col, int64_t window_ns, size_t min_periods, int ddof) {
    size_t n = ts_col.size();
    if (val_col.size() != n) throw std::runtime_error("ts_col and val_col must have the same size");
    auto out = Column::create(DataType::Float64, n, val_col.device(), val_col.name());
    if (n == 0) return out;

    const int64_t* ts = get_timestamp_ptr(ts_col);
    double* dst = out->data<double>();

    auto compute = [&](auto tag) {
        using T = decltype(tag);
        const T* vals = val_col.data<T>();

        size_t left = 0;
        double sum = 0.0;
        double sum_sq = 0.0;
        size_t valid_count = 0;

        for (size_t i = 0; i < n; ++i) {
            double v = static_cast<double>(vals[i]);
            if (!std::isnan(v)) {
                sum += v;
                sum_sq += v * v;
                valid_count++;
            }

            while (left <= i && (ts[i] - ts[left] >= window_ns)) {
                double left_v = static_cast<double>(vals[left]);
                if (!std::isnan(left_v)) {
                    sum -= left_v;
                    sum_sq -= left_v * left_v;
                    valid_count--;
                }
                left++;
            }

            if (valid_count >= min_periods && valid_count > static_cast<size_t>(ddof)) {
                double denom = static_cast<double>(valid_count - ddof);
                double var = (sum_sq - (sum * sum) / static_cast<double>(valid_count)) / denom;
                dst[i] = (var > 0.0) ? std::sqrt(var) : 0.0;
            } else {
                dst[i] = std::numeric_limits<double>::quiet_NaN();
            }
        }
    };

    if (val_col.type() == DataType::Float32) compute(float{});
    else if (val_col.type() == DataType::Float64) compute(double{});
    else if (val_col.type() == DataType::Int32) compute(int32_t{});
    else if (val_col.type() == DataType::Int64) compute(int64_t{});
    else throw std::runtime_error("rolling_time_std requires numeric val_col");

    return out;
}

std::shared_ptr<Column> rolling_time_var(const Column& ts_col, const Column& val_col, int64_t window_ns, size_t min_periods, int ddof) {
    size_t n = ts_col.size();
    if (val_col.size() != n) throw std::runtime_error("ts_col and val_col must have the same size");
    auto out = Column::create(DataType::Float64, n, val_col.device(), val_col.name());
    if (n == 0) return out;

    const int64_t* ts = get_timestamp_ptr(ts_col);
    double* dst = out->data<double>();

    auto compute = [&](auto tag) {
        using T = decltype(tag);
        const T* vals = val_col.data<T>();

        size_t left = 0;
        double sum = 0.0;
        double sum_sq = 0.0;
        size_t valid_count = 0;

        for (size_t i = 0; i < n; ++i) {
            double v = static_cast<double>(vals[i]);
            if (!std::isnan(v)) {
                sum += v;
                sum_sq += v * v;
                valid_count++;
            }

            while (left <= i && (ts[i] - ts[left] >= window_ns)) {
                double left_v = static_cast<double>(vals[left]);
                if (!std::isnan(left_v)) {
                    sum -= left_v;
                    sum_sq -= left_v * left_v;
                    valid_count--;
                }
                left++;
            }

            if (valid_count >= min_periods && valid_count > static_cast<size_t>(ddof)) {
                double denom = static_cast<double>(valid_count - ddof);
                double var = (sum_sq - (sum * sum) / static_cast<double>(valid_count)) / denom;
                dst[i] = (var > 0.0) ? var : 0.0;
            } else {
                dst[i] = std::numeric_limits<double>::quiet_NaN();
            }
        }
    };

    if (val_col.type() == DataType::Float32) compute(float{});
    else if (val_col.type() == DataType::Float64) compute(double{});
    else if (val_col.type() == DataType::Int32) compute(int32_t{});
    else if (val_col.type() == DataType::Int64) compute(int64_t{});
    else throw std::runtime_error("rolling_time_var requires numeric val_col");

    return out;
}

std::shared_ptr<Column> rolling_time_count(const Column& ts_col, const Column& val_col, int64_t window_ns, size_t min_periods) {
    size_t n = ts_col.size();
    if (val_col.size() != n) throw std::runtime_error("ts_col and val_col must have the same size");
    auto out = Column::create(DataType::Float64, n, val_col.device(), val_col.name());
    if (n == 0) return out;

    const int64_t* ts = get_timestamp_ptr(ts_col);
    double* dst = out->data<double>();

    auto compute = [&](auto tag) {
        using T = decltype(tag);
        const T* vals = val_col.data<T>();

        size_t left = 0;
        size_t valid_count = 0;

        for (size_t i = 0; i < n; ++i) {
            double v = static_cast<double>(vals[i]);
            if (!std::isnan(v)) {
                valid_count++;
            }

            while (left <= i && (ts[i] - ts[left] >= window_ns)) {
                double left_v = static_cast<double>(vals[left]);
                if (!std::isnan(left_v)) {
                    valid_count--;
                }
                left++;
            }

            if (valid_count >= min_periods) {
                dst[i] = static_cast<double>(valid_count);
            } else {
                dst[i] = std::numeric_limits<double>::quiet_NaN();
            }
        }
    };

    if (val_col.type() == DataType::Float32) compute(float{});
    else if (val_col.type() == DataType::Float64) compute(double{});
    else if (val_col.type() == DataType::Int32) compute(int32_t{});
    else if (val_col.type() == DataType::Int64) compute(int64_t{});
    else throw std::runtime_error("rolling_time_count requires numeric val_col");

    return out;
}

// ==============================================================================
// 5. OHLC Resampling
// ==============================================================================

static inline int64_t align_timestamp(int64_t t, int64_t rule_ns, const std::string& closed, const std::string& label) {
    int64_t bucket_start = 0;
    if (closed == "right") {
        // (t - 1) / rule_ns * rule_ns + rule_ns
        bucket_start = ((t - 1) / rule_ns) * rule_ns;
    } else {
        // [start, end)
        bucket_start = (t / rule_ns) * rule_ns;
    }
    if (label == "right") {
        return bucket_start + rule_ns;
    }
    return bucket_start;
}

std::shared_ptr<Table> resample_ohlc(const Column& ts_col, const Column& val_col, int64_t rule_ns,
                                    const std::string& closed, const std::string& label) {
    size_t n = ts_col.size();
    if (val_col.size() != n) throw std::runtime_error("ts_col and val_col must have the same size");
    if (rule_ns <= 0) throw std::runtime_error("rule_ns must be positive");

    const int64_t* ts = get_timestamp_ptr(ts_col);

    // Group rows into ordered buckets
    // Map bucket_timestamp -> vector of row indices
    std::map<int64_t, std::vector<size_t>> bucket_indices;
    for (size_t i = 0; i < n; ++i) {
        int64_t b = align_timestamp(ts[i], rule_ns, closed, label);
        bucket_indices[b].push_back(i);
    }

    size_t num_buckets = bucket_indices.size();
    auto out_ts = Column::create(DataType::Timestamp, num_buckets, ts_col.device(), "timestamp");
    auto out_open = Column::create(DataType::Float64, num_buckets, val_col.device(), "open");
    auto out_high = Column::create(DataType::Float64, num_buckets, val_col.device(), "high");
    auto out_low = Column::create(DataType::Float64, num_buckets, val_col.device(), "low");
    auto out_close = Column::create(DataType::Float64, num_buckets, val_col.device(), "close");

    int64_t* dst_ts = out_ts->data<int64_t>();
    double* dst_open = out_open->data<double>();
    double* dst_high = out_high->data<double>();
    double* dst_low = out_low->data<double>();
    double* dst_close = out_close->data<double>();

    auto compute_ohlc = [&](auto tag) {
        using T = decltype(tag);
        const T* vals = val_col.data<T>();

        size_t b_idx = 0;
        for (const auto& [bucket_time, row_indices] : bucket_indices) {
            dst_ts[b_idx] = bucket_time;

            double open_val = std::numeric_limits<double>::quiet_NaN();
            double high_val = -std::numeric_limits<double>::infinity();
            double low_val = std::numeric_limits<double>::infinity();
            double close_val = std::numeric_limits<double>::quiet_NaN();
            bool has_valid = false;

            for (size_t idx : row_indices) {
                double v = static_cast<double>(vals[idx]);
                if (!std::isnan(v)) {
                    if (!has_valid) {
                        open_val = v;
                        has_valid = true;
                    }
                    if (v > high_val) high_val = v;
                    if (v < low_val) low_val = v;
                    close_val = v;
                }
            }

            if (!has_valid) {
                dst_open[b_idx] = std::numeric_limits<double>::quiet_NaN();
                dst_high[b_idx] = std::numeric_limits<double>::quiet_NaN();
                dst_low[b_idx] = std::numeric_limits<double>::quiet_NaN();
                dst_close[b_idx] = std::numeric_limits<double>::quiet_NaN();
            } else {
                dst_open[b_idx] = open_val;
                dst_high[b_idx] = high_val;
                dst_low[b_idx] = low_val;
                dst_close[b_idx] = close_val;
            }
            b_idx++;
        }
    };

    if (val_col.type() == DataType::Float32) compute_ohlc(float{});
    else if (val_col.type() == DataType::Float64) compute_ohlc(double{});
    else if (val_col.type() == DataType::Int32) compute_ohlc(int32_t{});
    else if (val_col.type() == DataType::Int64) compute_ohlc(int64_t{});
    else throw std::runtime_error("resample_ohlc requires numeric val_col");

    auto tbl = std::make_shared<Table>();
    tbl->add_column(out_ts);
    tbl->add_column(out_open);
    tbl->add_column(out_high);
    tbl->add_column(out_low);
    tbl->add_column(out_close);
    return tbl;
}

// ==============================================================================
// 6. Multi-Column Resample Table
// ==============================================================================

std::shared_ptr<Table> resample_table(const Table& tbl, const std::string& ts_col_name, int64_t rule_ns,
                                      const std::vector<std::pair<std::string, std::string>>& aggs,
                                      const std::string& closed, const std::string& label) {
    if (!tbl.has_column(ts_col_name)) {
        throw std::runtime_error("Timestamp column '" + ts_col_name + "' not found in table");
    }
    const auto& ts_col = *tbl.get_column(ts_col_name);
    size_t n = ts_col.size();
    if (rule_ns <= 0) throw std::runtime_error("rule_ns must be positive");

    const int64_t* ts = get_timestamp_ptr(ts_col);

    // Group rows into ordered buckets
    std::map<int64_t, std::vector<size_t>> bucket_indices;
    for (size_t i = 0; i < n; ++i) {
        int64_t b = align_timestamp(ts[i], rule_ns, closed, label);
        bucket_indices[b].push_back(i);
    }

    size_t num_buckets = bucket_indices.size();
    auto out_ts = Column::create(DataType::Timestamp, num_buckets, ts_col.device(), ts_col_name);
    int64_t* dst_ts = out_ts->data<int64_t>();
    size_t b_idx = 0;
    for (const auto& [bucket_time, _] : bucket_indices) {
        dst_ts[b_idx++] = bucket_time;
    }

    auto result_tbl = std::make_shared<Table>();
    result_tbl->add_column(out_ts);

    for (const auto& agg_pair : aggs) {
        const std::string& col_name = agg_pair.first;
        const std::string& op = agg_pair.second;
        if (!tbl.has_column(col_name)) {
            throw std::runtime_error("Column '" + col_name + "' not found in table");
        }
        const auto& col = *tbl.get_column(col_name);
        std::string out_name = col_name + "_" + op;
        if (aggs.size() == 1 && op != "open" && op != "high" && op != "low" && op != "close") {
            out_name = col_name;
        }

        auto out_col = Column::create(DataType::Float64, num_buckets, col.device(), out_name);
        double* dst = out_col->data<double>();

        auto evaluate_col = [&](auto tag) {
            using T = decltype(tag);
            const T* vals = col.data<T>();

            size_t b = 0;
            for (const auto& bucket_item : bucket_indices) {
                const auto& row_indices = bucket_item.second;
                std::vector<double> valid_vals;
                valid_vals.reserve(row_indices.size());
                for (size_t idx : row_indices) {
                    double v = static_cast<double>(vals[idx]);
                    if (!std::isnan(v)) {
                        valid_vals.push_back(v);
                    }
                }

                if (op == "count") {
                    dst[b] = static_cast<double>(valid_vals.size());
                } else if (valid_vals.empty()) {
                    dst[b] = std::numeric_limits<double>::quiet_NaN();
                } else if (op == "first" || op == "open") {
                    dst[b] = valid_vals.front();
                } else if (op == "last" || op == "close") {
                    dst[b] = valid_vals.back();
                } else if (op == "min" || op == "low") {
                    dst[b] = *std::min_element(valid_vals.begin(), valid_vals.end());
                } else if (op == "max" || op == "high") {
                    dst[b] = *std::max_element(valid_vals.begin(), valid_vals.end());
                } else if (op == "sum") {
                    double s = 0.0;
                    for (double v : valid_vals) s += v;
                    dst[b] = s;
                } else if (op == "mean") {
                    double s = 0.0;
                    for (double v : valid_vals) s += v;
                    dst[b] = s / static_cast<double>(valid_vals.size());
                } else if (op == "median") {
                    std::sort(valid_vals.begin(), valid_vals.end());
                    size_t m = valid_vals.size();
                    if (m % 2 == 1) dst[b] = valid_vals[m / 2];
                    else dst[b] = (valid_vals[m / 2 - 1] + valid_vals[m / 2]) * 0.5;
                } else if (op == "std" || op == "var") {
                    if (valid_vals.size() <= 1) {
                        dst[b] = std::numeric_limits<double>::quiet_NaN();
                    } else {
                        double s = 0.0, s_sq = 0.0;
                        for (double v : valid_vals) { s += v; s_sq += v * v; }
                        double m = static_cast<double>(valid_vals.size());
                        double var = (s_sq - (s * s) / m) / (m - 1.0);
                        if (var < 0.0) var = 0.0;
                        dst[b] = (op == "std") ? std::sqrt(var) : var;
                    }
                } else {
                    throw std::runtime_error("Unsupported resample aggregation op: " + op);
                }
                b++;
            }
        };

        if (col.type() == DataType::Float32) evaluate_col(float{});
        else if (col.type() == DataType::Float64) evaluate_col(double{});
        else if (col.type() == DataType::Int32) evaluate_col(int32_t{});
        else if (col.type() == DataType::Int64 || col.type() == DataType::Timestamp) evaluate_col(int64_t{});
        else throw std::runtime_error("resample_table requires numeric column for aggregation: " + col_name);

        result_tbl->add_column(out_col);
    }

    return result_tbl;
}

} // namespace resample
} // namespace openkl
