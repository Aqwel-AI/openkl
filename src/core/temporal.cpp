#include "openkl/analytics/temporal.hpp"
#include "openkl/analytics/relational.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace openkl {
namespace temporal {

namespace {

inline int64_t days_from_civil(int32_t y, uint32_t m, uint32_t d) noexcept {
    y -= (m <= 2);
    const int64_t era = (y >= 0 ? y : y - 399) / 400;
    const uint32_t yoe = static_cast<uint32_t>(y - era * 400);
    const uint32_t doy = (153 * (m > 2 ? m - 3 : m + 9) + 2) / 5 + d - 1;
    const uint32_t doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + static_cast<int64_t>(doe) - 719468;
}

constexpr uint64_t INVALID_INDEX = static_cast<uint64_t>(-1);

struct KeyValue {
    bool is_int = false;
    bool is_str = false;
    int64_t i_val = 0;
    double d_val = 0.0;
    std::string s_val;

    bool operator==(const KeyValue& other) const {
        if (is_str && other.is_str) return s_val == other.s_val;
        if (is_int && other.is_int) return i_val == other.i_val;
        return d_val == other.d_val;
    }
};

struct KeyHasher {
    size_t operator()(const KeyValue& k) const {
        if (k.is_str) return std::hash<std::string>{}(k.s_val);
        return k.is_int ? std::hash<int64_t>{}(k.i_val) : std::hash<double>{}(k.d_val);
    }
};

KeyValue extract_by_key(const Column& col, uint64_t row) {
    KeyValue k;
    switch (col.type()) {
        case DataType::Int32:
            k.is_int = true;
            k.i_val = col.data<int32_t>()[row];
            k.d_val = static_cast<double>(k.i_val);
            break;
        case DataType::Int64:
        case DataType::Timestamp:
            k.is_int = true;
            k.i_val = col.data<int64_t>()[row];
            k.d_val = static_cast<double>(k.i_val);
            break;
        case DataType::UInt8:
        case DataType::Bool:
            k.is_int = true;
            k.i_val = col.data<uint8_t>()[row];
            k.d_val = static_cast<double>(k.i_val);
            break;
        case DataType::Float32:
            k.is_int = false;
            k.d_val = static_cast<double>(col.data<float>()[row]);
            break;
        case DataType::Float64:
            k.is_int = false;
            k.d_val = col.data<double>()[row];
            break;
        case DataType::String:
        case DataType::Categorical:
            k.is_str = true;
            k.s_val = std::string(col.get_string(row));
            break;
        case DataType::Decimal128:
            k.is_int = false;
            k.d_val = static_cast<double>(col.data<__int128_t>()[row]);
            break;
        case DataType::Vector:
            break;
    }
    return k;
}

} // namespace

DateTimeParts parse_epoch_nanos(int64_t epoch_nanos) {
    int64_t total_sec = epoch_nanos / 1000000000LL;
    int64_t nanos = epoch_nanos % 1000000000LL;
    if (nanos < 0) {
        nanos += 1000000000LL;
        total_sec -= 1;
    }
    int64_t days = total_sec / 86400LL;
    int64_t rem_sec = total_sec % 86400LL;
    if (rem_sec < 0) {
        rem_sec += 86400LL;
        days -= 1;
    }
    int32_t hour = static_cast<int32_t>(rem_sec / 3600);
    int32_t rem_hour = static_cast<int32_t>(rem_sec % 3600);
    int32_t minute = rem_hour / 60;
    int32_t second = rem_hour % 60;
    int32_t microsecond = static_cast<int32_t>(nanos / 1000);

    int64_t z = days + 719468;
    const int64_t era = (z >= 0 ? z : z - 146096) / 146097;
    const unsigned doe = static_cast<unsigned>(z - era * 146097);
    const unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const int64_t y = static_cast<int64_t>(yoe) + era * 400;
    const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const unsigned mp = (5 * doy + 2) / 153;
    const unsigned d = doy - (153 * mp + 2) / 5 + 1;
    const unsigned m = mp < 10 ? mp + 3 : mp - 9;
    const int32_t year = static_cast<int32_t>(y + (m <= 2));
    const bool is_leap = (year % 4 == 0 && (year % 100 != 0 || year % 400 == 0));
    int64_t dow = (days + 3) % 7;
    if (dow < 0) dow += 7;

    static const int days_before_month[2][13] = {
        {0, 0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334},
        {0, 0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335}
    };
    int32_t day_of_year = days_before_month[is_leap ? 1 : 0][m] + static_cast<int32_t>(d);
    int32_t quarter = static_cast<int32_t>((m - 1) / 3 + 1);

    DateTimeParts res;
    res.year = year;
    res.month = static_cast<int32_t>(m);
    res.day = static_cast<int32_t>(d);
    res.hour = hour;
    res.minute = minute;
    res.second = second;
    res.microsecond = microsecond;
    res.nanosecond = static_cast<int32_t>(nanos);
    res.dayofweek = static_cast<int32_t>(dow);
    res.dayofyear = day_of_year;
    res.quarter = quarter;
    res.is_leap_year = is_leap;
    return res;
}

int64_t make_epoch_nanos(int32_t year, int32_t month, int32_t day,
                         int32_t hour, int32_t minute, int32_t second,
                         int64_t nanos) {
    int64_t days = days_from_civil(year, static_cast<uint32_t>(month), static_cast<uint32_t>(day));
    int64_t total_sec = days * 86400LL + hour * 3600LL + minute * 60LL + second;
    return total_sec * 1000000000LL + nanos;
}

int64_t parse_iso8601(const std::string& str) {
    if (str.empty()) return 0;

    int32_t year = 1970;
    int32_t month = 1;
    int32_t day = 1;
    int32_t hour = 0;
    int32_t minute = 0;
    int32_t second = 0;
    int64_t nanos = 0;

    const char* ptr = str.c_str();
    // Parse year
    char* endptr = nullptr;
    year = static_cast<int32_t>(std::strtol(ptr, &endptr, 10));
    if (endptr && *endptr == '-') {
        ptr = endptr + 1;
        month = static_cast<int32_t>(std::strtol(ptr, &endptr, 10));
        if (endptr && *endptr == '-') {
            ptr = endptr + 1;
            day = static_cast<int32_t>(std::strtol(ptr, &endptr, 10));
        }
    }

    if (endptr && (*endptr == 'T' || *endptr == ' ' || *endptr == '_')) {
        ptr = endptr + 1;
        hour = static_cast<int32_t>(std::strtol(ptr, &endptr, 10));
        if (endptr && *endptr == ':') {
            ptr = endptr + 1;
            minute = static_cast<int32_t>(std::strtol(ptr, &endptr, 10));
            if (endptr && *endptr == ':') {
                ptr = endptr + 1;
                second = static_cast<int32_t>(std::strtol(ptr, &endptr, 10));
                if (endptr && *endptr == '.') {
                    ptr = endptr + 1;
                    // Read up to 9 digits for nanoseconds
                    int64_t frac = 0;
                    int digits = 0;
                    while (*ptr >= '0' && *ptr <= '9') {
                        if (digits < 9) {
                            frac = frac * 10 + (*ptr - '0');
                            digits++;
                        }
                        ptr++;
                    }
                    while (digits < 9) {
                        frac *= 10;
                        digits++;
                    }
                    nanos = frac;
                }
            }
        }
    }

    return make_epoch_nanos(year, month, day, hour, minute, second, nanos);
}

std::string format_iso8601(int64_t epoch_nanos, bool include_nanos) {
    DateTimeParts dt = parse_epoch_nanos(epoch_nanos);
    char buf[64];
    if (include_nanos && dt.nanosecond > 0) {
        std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d:%02d.%09d",
                      dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second, dt.nanosecond);
    } else {
        std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d %02d:%02d:%02d",
                      dt.year, dt.month, dt.day, dt.hour, dt.minute, dt.second);
    }
    return std::string(buf);
}

#define IMPLEMENT_TEMPORAL_EXTRACTOR(func_name, member, type_enum, cpp_type)                  \
std::shared_ptr<Column> func_name(const Column& col) {                                        \
    size_t n = col.size();                                                                    \
    auto out = Column::create(type_enum, n, col.device(), col.name() + "_" #member);          \
    const int64_t* in_data = (col.type() == DataType::Timestamp || col.type() == DataType::Int64) \
        ? col.data<int64_t>() : nullptr;                                                      \
    if (!in_data) {                                                                           \
        throw std::invalid_argument("Column must be of Timestamp or Int64 type");             \
    }                                                                                         \
    cpp_type* out_data = out->data<cpp_type>();                                               \
    for (size_t i = 0; i < n; ++i) {                                                          \
        DateTimeParts parts = parse_epoch_nanos(in_data[i]);                                   \
        out_data[i] = static_cast<cpp_type>(parts.member);                                    \
    }                                                                                         \
    return out;                                                                               \
}

IMPLEMENT_TEMPORAL_EXTRACTOR(extract_year, year, DataType::Int32, int32_t)
IMPLEMENT_TEMPORAL_EXTRACTOR(extract_month, month, DataType::Int32, int32_t)
IMPLEMENT_TEMPORAL_EXTRACTOR(extract_day, day, DataType::Int32, int32_t)
IMPLEMENT_TEMPORAL_EXTRACTOR(extract_hour, hour, DataType::Int32, int32_t)
IMPLEMENT_TEMPORAL_EXTRACTOR(extract_minute, minute, DataType::Int32, int32_t)
IMPLEMENT_TEMPORAL_EXTRACTOR(extract_second, second, DataType::Int32, int32_t)
IMPLEMENT_TEMPORAL_EXTRACTOR(extract_microsecond, microsecond, DataType::Int32, int32_t)
IMPLEMENT_TEMPORAL_EXTRACTOR(extract_nanosecond, nanosecond, DataType::Int32, int32_t)
IMPLEMENT_TEMPORAL_EXTRACTOR(extract_dayofweek, dayofweek, DataType::Int32, int32_t)
IMPLEMENT_TEMPORAL_EXTRACTOR(extract_dayofyear, dayofyear, DataType::Int32, int32_t)
IMPLEMENT_TEMPORAL_EXTRACTOR(extract_quarter, quarter, DataType::Int32, int32_t)
IMPLEMENT_TEMPORAL_EXTRACTOR(extract_is_leap_year, is_leap_year, DataType::UInt8, uint8_t)

std::shared_ptr<Column> floor_timestamp(const Column& col, int64_t unit_ns) {
    if (unit_ns <= 0) throw std::invalid_argument("unit_ns must be positive");
    size_t n = col.size();
    auto out = Column::create(DataType::Timestamp, n, col.device(), col.name() + "_floor");
    const int64_t* in_data = col.data<int64_t>();
    int64_t* out_data = out->data<int64_t>();

    for (size_t i = 0; i < n; ++i) {
        int64_t v = in_data[i];
        out_data[i] = (v >= 0) ? (v / unit_ns) * unit_ns : ((v - unit_ns + 1) / unit_ns) * unit_ns;
    }
    return out;
}

std::shared_ptr<Column> ceil_timestamp(const Column& col, int64_t unit_ns) {
    if (unit_ns <= 0) throw std::invalid_argument("unit_ns must be positive");
    size_t n = col.size();
    auto out = Column::create(DataType::Timestamp, n, col.device(), col.name() + "_ceil");
    const int64_t* in_data = col.data<int64_t>();
    int64_t* out_data = out->data<int64_t>();

    for (size_t i = 0; i < n; ++i) {
        int64_t v = in_data[i];
        out_data[i] = (v >= 0) ? ((v + unit_ns - 1) / unit_ns) * unit_ns : (v / unit_ns) * unit_ns;
    }
    return out;
}

std::shared_ptr<Column> round_timestamp(const Column& col, int64_t unit_ns) {
    if (unit_ns <= 0) throw std::invalid_argument("unit_ns must be positive");
    size_t n = col.size();
    auto out = Column::create(DataType::Timestamp, n, col.device(), col.name() + "_round");
    const int64_t* in_data = col.data<int64_t>();
    int64_t* out_data = out->data<int64_t>();

    int64_t half = unit_ns / 2;
    for (size_t i = 0; i < n; ++i) {
        int64_t v = in_data[i] + half;
        out_data[i] = (v >= 0) ? (v / unit_ns) * unit_ns : ((v - unit_ns + 1) / unit_ns) * unit_ns;
    }
    return out;
}

std::shared_ptr<Column> to_timestamp_column(const Column& col) {
    size_t n = col.size();
    auto out = Column::create(DataType::Timestamp, n, col.device(), col.name());
    int64_t* out_data = out->data<int64_t>();

    if (col.type() == DataType::String || col.type() == DataType::Categorical) {
        for (size_t i = 0; i < n; ++i) {
            std::string_view s = col.get_string(i);
            out_data[i] = parse_iso8601(std::string(s));
        }
    } else if (col.type() == DataType::Int64 || col.type() == DataType::Timestamp) {
        std::memcpy(out_data, col.data<int64_t>(), n * sizeof(int64_t));
    } else if (col.type() == DataType::Int32) {
        const int32_t* src = col.data<int32_t>();
        for (size_t i = 0; i < n; ++i) {
            // treat int32 as seconds since epoch, convert to nanoseconds
            out_data[i] = static_cast<int64_t>(src[i]) * 1000000000LL;
        }
    } else if (col.type() == DataType::Float64) {
        const double* src = col.data<double>();
        for (size_t i = 0; i < n; ++i) {
            // treat float64 as epoch seconds
            out_data[i] = static_cast<int64_t>(src[i] * 1e9);
        }
    } else {
        throw std::invalid_argument("Unsupported column type for timestamp conversion: " + data_type_name(col.type()));
    }

    return out;
}

std::shared_ptr<Table> merge_asof(
    const Table& left,
    const Table& right,
    const std::string& on_col,
    const std::string& by_col,
    const std::string& direction,
    int64_t tolerance_ns,
    const std::string& left_suffix,
    const std::string& right_suffix
) {
    if (!left.has_column(on_col)) {
        throw std::invalid_argument("Left table does not contain on_col: " + on_col);
    }
    if (!right.has_column(on_col)) {
        throw std::invalid_argument("Right table does not contain on_col: " + on_col);
    }

    bool has_by = !by_col.empty();
    if (has_by) {
        if (!left.has_column(by_col)) throw std::invalid_argument("Left table does not contain by_col: " + by_col);
        if (!right.has_column(by_col)) throw std::invalid_argument("Right table does not contain by_col: " + by_col);
    }

    auto left_on = left.get_column(on_col);
    auto right_on = right.get_column(on_col);

    const int64_t* left_times = left_on->data<int64_t>();
    const int64_t* right_times = right_on->data<int64_t>();

    size_t n_left = left.num_rows();
    size_t n_right = right.num_rows();

    struct RightRowRef {
        int64_t time;
        uint64_t row_idx;
        bool operator<(const RightRowRef& other) const {
            return time < other.time;
        }
    };

    // Partition right table by by_key (or single partition)
    std::unordered_map<KeyValue, std::vector<RightRowRef>, KeyHasher> right_partitions;
    std::vector<RightRowRef> right_unpartitioned;

    if (has_by) {
        auto right_by_col = right.get_column(by_col);
        for (size_t r = 0; r < n_right; ++r) {
            KeyValue k = extract_by_key(*right_by_col, r);
            right_partitions[k].push_back({right_times[r], static_cast<uint64_t>(r)});
        }
        for (auto& pair : right_partitions) {
            std::sort(pair.second.begin(), pair.second.end());
        }
    } else {
        right_unpartitioned.reserve(n_right);
        for (size_t r = 0; r < n_right; ++r) {
            right_unpartitioned.push_back({right_times[r], static_cast<uint64_t>(r)});
        }
        std::sort(right_unpartitioned.begin(), right_unpartitioned.end());
    }

    std::vector<uint64_t> matched_right(n_left, INVALID_INDEX);
    std::shared_ptr<Column> left_by_col = has_by ? left.get_column(by_col) : nullptr;

    bool is_backward = (direction == "backward");
    bool is_forward = (direction == "forward");
    bool is_nearest = (direction == "nearest");

    if (!is_backward && !is_forward && !is_nearest) {
        throw std::invalid_argument("Invalid direction: " + direction + ". Expected 'backward', 'forward', or 'nearest'.");
    }

    for (size_t l = 0; l < n_left; ++l) {
        int64_t l_time = left_times[l];
        const std::vector<RightRowRef>* plist = nullptr;

        if (has_by) {
            KeyValue k = extract_by_key(*left_by_col, l);
            auto it = right_partitions.find(k);
            if (it != right_partitions.end()) {
                plist = &it->second;
            }
        } else {
            plist = &right_unpartitioned;
        }

        if (!plist || plist->empty()) {
            continue;
        }

        const auto& part = *plist;
        RightRowRef target{l_time, 0};

        if (is_backward) {
            // upper_bound finds first element > l_time
            auto it = std::upper_bound(part.begin(), part.end(), target);
            if (it != part.begin()) {
                --it;
                int64_t diff = std::abs(l_time - it->time);
                if (tolerance_ns < 0 || diff <= tolerance_ns) {
                    matched_right[l] = it->row_idx;
                }
            }
        } else if (is_forward) {
            // lower_bound finds first element >= l_time
            auto it = std::lower_bound(part.begin(), part.end(), target);
            if (it != part.end()) {
                int64_t diff = std::abs(it->time - l_time);
                if (tolerance_ns < 0 || diff <= tolerance_ns) {
                    matched_right[l] = it->row_idx;
                }
            }
        } else if (is_nearest) {
            auto it = std::lower_bound(part.begin(), part.end(), target);
            uint64_t cand_idx = INVALID_INDEX;
            int64_t min_diff = -1;

            if (it != part.end()) {
                cand_idx = it->row_idx;
                min_diff = std::abs(it->time - l_time);
            }
            if (it != part.begin()) {
                auto prev = std::prev(it);
                int64_t prev_diff = std::abs(l_time - prev->time);
                if (min_diff < 0 || prev_diff <= min_diff) { // tie-breaker to backward
                    cand_idx = prev->row_idx;
                    min_diff = prev_diff;
                }
            }

            if (cand_idx != INVALID_INDEX) {
                if (tolerance_ns < 0 || min_diff <= tolerance_ns) {
                    matched_right[l] = cand_idx;
                }
            }
        }
    }

    // Build output columns
    std::vector<std::shared_ptr<Column>> out_columns;

    std::vector<uint64_t> left_seq(n_left);
    for (size_t i = 0; i < n_left; ++i) left_seq[i] = i;

    // 1. Add all left columns
    for (const auto& name : left.column_names()) {
        auto col = left.get_column(name);
        std::string out_name = name;
        if (right.has_column(name) && name != on_col && name != by_col) {
            out_name += left_suffix;
        }
        auto col_copy = relational::take(*col, left_seq.data(), n_left);
        col_copy->set_name(out_name);
        out_columns.push_back(col_copy);
    }

    // 2. Gather matching right columns (skipping on_col and by_col if identical)
    for (const auto& name : right.column_names()) {
        if (name == on_col || (has_by && name == by_col)) {
            continue;
        }

        std::string out_name = name;
        if (left.has_column(name)) {
            out_name += right_suffix;
        }

        auto r_col = right.get_column(name);
        auto gathered_col = relational::take(*r_col, matched_right.data(), n_left);
        gathered_col->set_name(out_name);
        out_columns.push_back(gathered_col);
    }

    return std::make_shared<Table>(out_columns);
}

} // namespace temporal
} // namespace openkl
