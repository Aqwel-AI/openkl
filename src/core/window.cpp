#include "openkl/analytics/window.hpp"
#include "openkl/analytics/relational.hpp"
#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace openkl {
namespace window {

namespace {

int compare_col_rows(const Column& col, uint64_t a, uint64_t b) {
    switch (col.type()) {
        case DataType::Float32: {
            float va = col.data<float>()[a];
            float vb = col.data<float>()[b];
            bool na = std::isnan(va);
            bool nb = std::isnan(vb);
            if (na && nb) return 0;
            if (na) return 1;
            if (nb) return -1;
            return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
        }
        case DataType::Float64: {
            double va = col.data<double>()[a];
            double vb = col.data<double>()[b];
            bool na = std::isnan(va);
            bool nb = std::isnan(vb);
            if (na && nb) return 0;
            if (na) return 1;
            if (nb) return -1;
            return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
        }
        case DataType::Int32: {
            int32_t va = col.data<int32_t>()[a];
            int32_t vb = col.data<int32_t>()[b];
            return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
        }
        case DataType::Int64:
        case DataType::Timestamp: {
            int64_t va = col.data<int64_t>()[a];
            int64_t vb = col.data<int64_t>()[b];
            return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
        }
        case DataType::UInt8:
        case DataType::Bool: {
            uint8_t va = col.data<uint8_t>()[a];
            uint8_t vb = col.data<uint8_t>()[b];
            return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
        }
        case DataType::String:
        case DataType::Categorical: {
            auto sa = col.get_string(a);
            auto sb = col.get_string(b);
            int cmp = sa.compare(sb);
            return (cmp < 0) ? -1 : ((cmp > 0) ? 1 : 0);
        }
        case DataType::Decimal128: {
            __int128_t va = col.data<__int128_t>()[a];
            __int128_t vb = col.data<__int128_t>()[b];
            return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
        }
        case DataType::Vector:
            return 0;
    }
    return 0;
}

} // anonymous namespace

// ==============================================================================
// 1. Shift
// ==============================================================================
std::shared_ptr<Column> shift(const Column& col, int64_t periods, double fill_value) {
    size_t n = col.size();
    if (n == 0) {
        return Column::create(col.type(), 0, col.device(), col.name());
    }

    if (periods == 0) {
        // Return duplicate of column
        uint64_t* idxs = new uint64_t[n];
        for (size_t i = 0; i < n; ++i) idxs[i] = i;
        auto res = relational::take(col, idxs, n);
        delete[] idxs;
        return res;
    }

    bool nan_fill = std::isnan(fill_value);
    DataType out_type = col.type();
    if ((col.type() == DataType::Int32 || col.type() == DataType::Int64 ||
         col.type() == DataType::UInt8 || col.type() == DataType::Bool) && nan_fill) {
        out_type = DataType::Float64;
    }

    if (col.type() == DataType::String || col.type() == DataType::Categorical) {
        std::vector<std::string> out_strings;
        out_strings.reserve(n);
        for (size_t i = 0; i < n; ++i) {
            int64_t src_idx = static_cast<int64_t>(i) - periods;
            if (src_idx >= 0 && src_idx < static_cast<int64_t>(n)) {
                out_strings.emplace_back(col.get_string(static_cast<size_t>(src_idx)));
            } else {
                out_strings.emplace_back("");
            }
        }
        return (col.type() == DataType::Categorical)
            ? Column::from_categorical(out_strings, col.device(), col.name())
            : Column::from_strings(out_strings, col.device(), col.name());
    }

    auto out = Column::create(out_type, n, col.device(), col.name());

    auto do_shift = [&](auto in_tag, auto out_tag) {
        using InT = decltype(in_tag);
        using OutT = decltype(out_tag);
        const InT* src = col.data<InT>();
        OutT* dst = out->data<OutT>();
        OutT fill = static_cast<OutT>(fill_value);

        for (size_t i = 0; i < n; ++i) {
            int64_t src_idx = static_cast<int64_t>(i) - periods;
            if (src_idx >= 0 && src_idx < static_cast<int64_t>(n)) {
                dst[i] = static_cast<OutT>(src[src_idx]);
            } else {
                dst[i] = fill;
            }
        }
    };

    if (col.type() == DataType::Float32) {
        do_shift(float{}, float{});
    } else if (col.type() == DataType::Float64) {
        do_shift(double{}, double{});
    } else if (col.type() == DataType::Int32) {
        if (out_type == DataType::Float64) do_shift(int32_t{}, double{});
        else do_shift(int32_t{}, int32_t{});
    } else if (col.type() == DataType::Int64) {
        if (out_type == DataType::Float64) do_shift(int64_t{}, double{});
        else do_shift(int64_t{}, int64_t{});
    } else if (col.type() == DataType::UInt8 || col.type() == DataType::Bool) {
        if (out_type == DataType::Float64) do_shift(uint8_t{}, double{});
        else do_shift(uint8_t{}, uint8_t{});
    }

    return out;
}

// ==============================================================================
// 2. Discrete Difference
// ==============================================================================
std::shared_ptr<Column> diff(const Column& col, int64_t periods) {
    size_t n = col.size();
    DataType out_type = (col.type() == DataType::Float32) ? DataType::Float32 : DataType::Float64;
    auto out = Column::create(out_type, n, col.device(), col.name());

    auto do_diff = [&](auto in_tag, auto out_tag) {
        using InT = decltype(in_tag);
        using OutT = decltype(out_tag);
        const InT* src = col.data<InT>();
        OutT* dst = out->data<OutT>();
        OutT nan_val = std::numeric_limits<OutT>::quiet_NaN();

        for (size_t i = 0; i < n; ++i) {
            int64_t src_idx = static_cast<int64_t>(i) - periods;
            if (src_idx >= 0 && src_idx < static_cast<int64_t>(n)) {
                dst[i] = static_cast<OutT>(src[i]) - static_cast<OutT>(src[src_idx]);
            } else {
                dst[i] = nan_val;
            }
        }
    };

    if (col.type() == DataType::Float32) do_diff(float{}, float{});
    else if (col.type() == DataType::Float64) do_diff(double{}, double{});
    else if (col.type() == DataType::Int32) do_diff(int32_t{}, double{});
    else if (col.type() == DataType::Int64) do_diff(int64_t{}, double{});
    else if (col.type() == DataType::UInt8 || col.type() == DataType::Bool) do_diff(uint8_t{}, double{});
    else throw std::runtime_error("diff is only supported on numeric columns");

    return out;
}

// ==============================================================================
// 3. Percentage Change
// ==============================================================================
std::shared_ptr<Column> pct_change(const Column& col, int64_t periods) {
    size_t n = col.size();
    DataType out_type = (col.type() == DataType::Float32) ? DataType::Float32 : DataType::Float64;
    auto out = Column::create(out_type, n, col.device(), col.name());

    auto do_pct = [&](auto in_tag, auto out_tag) {
        using InT = decltype(in_tag);
        using OutT = decltype(out_tag);
        const InT* src = col.data<InT>();
        OutT* dst = out->data<OutT>();
        OutT nan_val = std::numeric_limits<OutT>::quiet_NaN();

        for (size_t i = 0; i < n; ++i) {
            int64_t src_idx = static_cast<int64_t>(i) - periods;
            if (src_idx >= 0 && src_idx < static_cast<int64_t>(n)) {
                OutT denom = static_cast<OutT>(src[src_idx]);
                if (denom == static_cast<OutT>(0)) {
                    dst[i] = nan_val;
                } else {
                    dst[i] = (static_cast<OutT>(src[i]) - denom) / denom;
                }
            } else {
                dst[i] = nan_val;
            }
        }
    };

    if (col.type() == DataType::Float32) do_pct(float{}, float{});
    else if (col.type() == DataType::Float64) do_pct(double{}, double{});
    else if (col.type() == DataType::Int32) do_pct(int32_t{}, double{});
    else if (col.type() == DataType::Int64) do_pct(int64_t{}, double{});
    else if (col.type() == DataType::UInt8 || col.type() == DataType::Bool) do_pct(uint8_t{}, double{});
    else throw std::runtime_error("pct_change is only supported on numeric columns");

    return out;
}

// ==============================================================================
// 4. Ranking
// ==============================================================================
std::shared_ptr<Column> rank(const Column& col, RankMethod method, bool ascending) {
    size_t n = col.size();
    auto out = Column::create(DataType::Float64, n, col.device(), col.name());
    if (n == 0) return out;

    std::vector<uint64_t> order = relational::argsort(col, ascending);
    double* dst = out->data<double>();

    size_t i = 0;
    int64_t dense_rank = 0;
    while (i < n) {
        size_t j = i + 1;
        while (j < n && compare_col_rows(col, order[i], order[j]) == 0) {
            j++;
        }
        dense_rank++;
        double r_min = static_cast<double>(i + 1);
        double r_max = static_cast<double>(j);
        double r_avg = (r_min + r_max) / 2.0;

        for (size_t k = i; k < j; ++k) {
            uint64_t orig = order[k];
            switch (method) {
                case RankMethod::Average: dst[orig] = r_avg; break;
                case RankMethod::Min: dst[orig] = r_min; break;
                case RankMethod::Max: dst[orig] = r_max; break;
                case RankMethod::Dense: dst[orig] = static_cast<double>(dense_rank); break;
                case RankMethod::First: dst[orig] = static_cast<double>(k + 1); break;
            }
        }
        i = j;
    }

    return out;
}

// ==============================================================================
// 5. Rolling Window Aggregations
// ==============================================================================
template<typename InT, typename OutT>
static std::shared_ptr<Column> calc_rolling_sum(const Column& col, size_t window, size_t min_periods) {
    size_t n = col.size();
    if (min_periods == 0) min_periods = window;
    DataType dt = (sizeof(OutT) == 4) ? DataType::Float32 : DataType::Float64;
    auto out = Column::create(dt, n, col.device(), col.name());
    const InT* src = col.data<InT>();
    OutT* dst = out->data<OutT>();
    OutT nan_val = std::numeric_limits<OutT>::quiet_NaN();

    OutT current_sum = 0;
    size_t valid_count = 0;

    for (size_t i = 0; i < n; ++i) {
        OutT val = static_cast<OutT>(src[i]);
        if (!std::isnan(val)) {
            current_sum += val;
            valid_count++;
        }
        if (i >= window) {
            OutT old_val = static_cast<OutT>(src[i - window]);
            if (!std::isnan(old_val)) {
                current_sum -= old_val;
                valid_count--;
            }
        }
        if (valid_count < min_periods || (i + 1) < min_periods) {
            dst[i] = nan_val;
        } else {
            dst[i] = current_sum;
        }
    }
    return out;
}

std::shared_ptr<Column> rolling_sum(const Column& col, size_t window, size_t min_periods) {
    if (window == 0) throw std::invalid_argument("Window size must be greater than 0");
    if (col.type() == DataType::Float32) return calc_rolling_sum<float, float>(col, window, min_periods);
    else if (col.type() == DataType::Float64) return calc_rolling_sum<double, double>(col, window, min_periods);
    else if (col.type() == DataType::Int32) return calc_rolling_sum<int32_t, double>(col, window, min_periods);
    else if (col.type() == DataType::Int64) return calc_rolling_sum<int64_t, double>(col, window, min_periods);
    else if (col.type() == DataType::UInt8 || col.type() == DataType::Bool) return calc_rolling_sum<uint8_t, double>(col, window, min_periods);
    throw std::runtime_error("rolling_sum is only supported on numeric columns");
}

template<typename InT, typename OutT>
static std::shared_ptr<Column> calc_rolling_mean(const Column& col, size_t window, size_t min_periods) {
    size_t n = col.size();
    if (min_periods == 0) min_periods = window;
    DataType dt = (sizeof(OutT) == 4) ? DataType::Float32 : DataType::Float64;
    auto out = Column::create(dt, n, col.device(), col.name());
    const InT* src = col.data<InT>();
    OutT* dst = out->data<OutT>();
    OutT nan_val = std::numeric_limits<OutT>::quiet_NaN();

    OutT current_sum = 0;
    size_t valid_count = 0;

    for (size_t i = 0; i < n; ++i) {
        OutT val = static_cast<OutT>(src[i]);
        if (!std::isnan(val)) {
            current_sum += val;
            valid_count++;
        }
        if (i >= window) {
            OutT old_val = static_cast<OutT>(src[i - window]);
            if (!std::isnan(old_val)) {
                current_sum -= old_val;
                valid_count--;
            }
        }
        if (valid_count < min_periods || (i + 1) < min_periods) {
            dst[i] = nan_val;
        } else {
            dst[i] = current_sum / static_cast<OutT>(valid_count);
        }
    }
    return out;
}

std::shared_ptr<Column> rolling_mean(const Column& col, size_t window, size_t min_periods) {
    if (window == 0) throw std::invalid_argument("Window size must be greater than 0");
    if (col.type() == DataType::Float32) return calc_rolling_mean<float, float>(col, window, min_periods);
    else if (col.type() == DataType::Float64) return calc_rolling_mean<double, double>(col, window, min_periods);
    else if (col.type() == DataType::Int32) return calc_rolling_mean<int32_t, double>(col, window, min_periods);
    else if (col.type() == DataType::Int64) return calc_rolling_mean<int64_t, double>(col, window, min_periods);
    else if (col.type() == DataType::UInt8 || col.type() == DataType::Bool) return calc_rolling_mean<uint8_t, double>(col, window, min_periods);
    throw std::runtime_error("rolling_mean is only supported on numeric columns");
}

template<typename InT, typename OutT, bool IsMin>
static std::shared_ptr<Column> calc_rolling_extrema(const Column& col, size_t window, size_t min_periods) {
    size_t n = col.size();
    if (min_periods == 0) min_periods = window;
    DataType dt = (sizeof(OutT) == 4) ? DataType::Float32 : DataType::Float64;
    auto out = Column::create(dt, n, col.device(), col.name());
    const InT* src = col.data<InT>();
    OutT* dst = out->data<OutT>();
    OutT nan_val = std::numeric_limits<OutT>::quiet_NaN();

    std::deque<size_t> dq;
    for (size_t i = 0; i < n; ++i) {
        // Pop out of range elements
        while (!dq.empty() && dq.front() + window <= i) {
            dq.pop_front();
        }
        OutT val = static_cast<OutT>(src[i]);
        if constexpr (IsMin) {
            while (!dq.empty() && static_cast<OutT>(src[dq.back()]) >= val) {
                dq.pop_back();
            }
        } else {
            while (!dq.empty() && static_cast<OutT>(src[dq.back()]) <= val) {
                dq.pop_back();
            }
        }
        dq.push_back(i);

        if ((i + 1) < min_periods) {
            dst[i] = nan_val;
        } else {
            dst[i] = static_cast<OutT>(src[dq.front()]);
        }
    }
    return out;
}

std::shared_ptr<Column> rolling_min(const Column& col, size_t window, size_t min_periods) {
    if (window == 0) throw std::invalid_argument("Window size must be greater than 0");
    if (col.type() == DataType::Float32) return calc_rolling_extrema<float, float, true>(col, window, min_periods);
    else if (col.type() == DataType::Float64) return calc_rolling_extrema<double, double, true>(col, window, min_periods);
    else if (col.type() == DataType::Int32) return calc_rolling_extrema<int32_t, double, true>(col, window, min_periods);
    else if (col.type() == DataType::Int64) return calc_rolling_extrema<int64_t, double, true>(col, window, min_periods);
    else if (col.type() == DataType::UInt8 || col.type() == DataType::Bool) return calc_rolling_extrema<uint8_t, double, true>(col, window, min_periods);
    throw std::runtime_error("rolling_min is only supported on numeric columns");
}

std::shared_ptr<Column> rolling_max(const Column& col, size_t window, size_t min_periods) {
    if (window == 0) throw std::invalid_argument("Window size must be greater than 0");
    if (col.type() == DataType::Float32) return calc_rolling_extrema<float, float, false>(col, window, min_periods);
    else if (col.type() == DataType::Float64) return calc_rolling_extrema<double, double, false>(col, window, min_periods);
    else if (col.type() == DataType::Int32) return calc_rolling_extrema<int32_t, double, false>(col, window, min_periods);
    else if (col.type() == DataType::Int64) return calc_rolling_extrema<int64_t, double, false>(col, window, min_periods);
    else if (col.type() == DataType::UInt8 || col.type() == DataType::Bool) return calc_rolling_extrema<uint8_t, double, false>(col, window, min_periods);
    throw std::runtime_error("rolling_max is only supported on numeric columns");
}

template<typename InT, typename OutT, bool IsStd>
static std::shared_ptr<Column> calc_rolling_var_std(const Column& col, size_t window, size_t min_periods, int ddof) {
    size_t n = col.size();
    if (min_periods == 0) min_periods = window;
    DataType dt = (sizeof(OutT) == 4) ? DataType::Float32 : DataType::Float64;
    auto out = Column::create(dt, n, col.device(), col.name());
    const InT* src = col.data<InT>();
    OutT* dst = out->data<OutT>();
    OutT nan_val = std::numeric_limits<OutT>::quiet_NaN();

    OutT sum1 = 0;
    OutT sum2 = 0;
    size_t valid_count = 0;

    for (size_t i = 0; i < n; ++i) {
        OutT val = static_cast<OutT>(src[i]);
        if (!std::isnan(val)) {
            sum1 += val;
            sum2 += val * val;
            valid_count++;
        }
        if (i >= window) {
            OutT old_val = static_cast<OutT>(src[i - window]);
            if (!std::isnan(old_val)) {
                sum1 -= old_val;
                sum2 -= old_val * old_val;
                valid_count--;
            }
        }
        if (valid_count < min_periods || valid_count <= static_cast<size_t>(ddof) || (i + 1) < min_periods) {
            dst[i] = nan_val;
        } else {
            OutT denom = static_cast<OutT>(valid_count - ddof);
            OutT numer = sum2 - (sum1 * sum1) / static_cast<OutT>(valid_count);
            if (numer < 0) numer = 0;
            OutT v = numer / denom;
            dst[i] = IsStd ? std::sqrt(v) : v;
        }
    }
    return out;
}

std::shared_ptr<Column> rolling_var(const Column& col, size_t window, size_t min_periods, int ddof) {
    if (window == 0) throw std::invalid_argument("Window size must be greater than 0");
    if (col.type() == DataType::Float32) return calc_rolling_var_std<float, float, false>(col, window, min_periods, ddof);
    else if (col.type() == DataType::Float64) return calc_rolling_var_std<double, double, false>(col, window, min_periods, ddof);
    else if (col.type() == DataType::Int32) return calc_rolling_var_std<int32_t, double, false>(col, window, min_periods, ddof);
    else if (col.type() == DataType::Int64) return calc_rolling_var_std<int64_t, double, false>(col, window, min_periods, ddof);
    else if (col.type() == DataType::UInt8 || col.type() == DataType::Bool) return calc_rolling_var_std<uint8_t, double, false>(col, window, min_periods, ddof);
    throw std::runtime_error("rolling_var is only supported on numeric columns");
}

std::shared_ptr<Column> rolling_std(const Column& col, size_t window, size_t min_periods, int ddof) {
    if (window == 0) throw std::invalid_argument("Window size must be greater than 0");
    if (col.type() == DataType::Float32) return calc_rolling_var_std<float, float, true>(col, window, min_periods, ddof);
    else if (col.type() == DataType::Float64) return calc_rolling_var_std<double, double, true>(col, window, min_periods, ddof);
    else if (col.type() == DataType::Int32) return calc_rolling_var_std<int32_t, double, true>(col, window, min_periods, ddof);
    else if (col.type() == DataType::Int64) return calc_rolling_var_std<int64_t, double, true>(col, window, min_periods, ddof);
    else if (col.type() == DataType::UInt8 || col.type() == DataType::Bool) return calc_rolling_var_std<uint8_t, double, true>(col, window, min_periods, ddof);
    throw std::runtime_error("rolling_std is only supported on numeric columns");
}

// ==============================================================================
// 6. Cumulative Functions
// ==============================================================================
std::shared_ptr<Column> cumsum(const Column& col) {
    size_t n = col.size();
    if (n == 0) return Column::create(col.type(), 0, col.device(), col.name());

    auto do_cumsum = [&](auto in_tag, auto out_tag, DataType out_dt) {
        using InT = decltype(in_tag);
        using OutT = decltype(out_tag);
        auto out = Column::create(out_dt, n, col.device(), col.name());
        const InT* src = col.data<InT>();
        OutT* dst = out->data<OutT>();
        OutT acc = 0;
        for (size_t i = 0; i < n; ++i) {
            acc += static_cast<OutT>(src[i]);
            dst[i] = acc;
        }
        return out;
    };

    if (col.type() == DataType::Float32) return do_cumsum(float{}, float{}, DataType::Float32);
    else if (col.type() == DataType::Float64) return do_cumsum(double{}, double{}, DataType::Float64);
    else if (col.type() == DataType::Int32) return do_cumsum(int32_t{}, int64_t{}, DataType::Int64);
    else if (col.type() == DataType::Int64) return do_cumsum(int64_t{}, int64_t{}, DataType::Int64);
    else if (col.type() == DataType::UInt8 || col.type() == DataType::Bool) return do_cumsum(uint8_t{}, int64_t{}, DataType::Int64);
    throw std::runtime_error("cumsum is only supported on numeric columns");
}

std::shared_ptr<Column> cumprod(const Column& col) {
    size_t n = col.size();
    if (n == 0) return Column::create(col.type(), 0, col.device(), col.name());

    auto do_cumprod = [&](auto in_tag, auto out_tag, DataType out_dt) {
        using InT = decltype(in_tag);
        using OutT = decltype(out_tag);
        auto out = Column::create(out_dt, n, col.device(), col.name());
        const InT* src = col.data<InT>();
        OutT* dst = out->data<OutT>();
        OutT acc = 1;
        for (size_t i = 0; i < n; ++i) {
            acc *= static_cast<OutT>(src[i]);
            dst[i] = acc;
        }
        return out;
    };

    if (col.type() == DataType::Float32) return do_cumprod(float{}, float{}, DataType::Float32);
    else if (col.type() == DataType::Float64) return do_cumprod(double{}, double{}, DataType::Float64);
    else if (col.type() == DataType::Int32) return do_cumprod(int32_t{}, int64_t{}, DataType::Int64);
    else if (col.type() == DataType::Int64) return do_cumprod(int64_t{}, int64_t{}, DataType::Int64);
    else if (col.type() == DataType::UInt8 || col.type() == DataType::Bool) return do_cumprod(uint8_t{}, int64_t{}, DataType::Int64);
    throw std::runtime_error("cumprod is only supported on numeric columns");
}

std::shared_ptr<Column> cummin(const Column& col) {
    size_t n = col.size();
    if (n == 0) return Column::create(col.type(), 0, col.device(), col.name());

    auto do_cummin = [&](auto tag, DataType dt) {
        using T = decltype(tag);
        auto out = Column::create(dt, n, col.device(), col.name());
        const T* src = col.data<T>();
        T* dst = out->data<T>();
        T m = src[0];
        for (size_t i = 0; i < n; ++i) {
            if (src[i] < m) m = src[i];
            dst[i] = m;
        }
        return out;
    };

    if (col.type() == DataType::Float32) return do_cummin(float{}, DataType::Float32);
    else if (col.type() == DataType::Float64) return do_cummin(double{}, DataType::Float64);
    else if (col.type() == DataType::Int32) return do_cummin(int32_t{}, DataType::Int32);
    else if (col.type() == DataType::Int64) return do_cummin(int64_t{}, DataType::Int64);
    else if (col.type() == DataType::UInt8 || col.type() == DataType::Bool) return do_cummin(uint8_t{}, DataType::UInt8);
    throw std::runtime_error("cummin is only supported on numeric columns");
}

std::shared_ptr<Column> cummax(const Column& col) {
    size_t n = col.size();
    if (n == 0) return Column::create(col.type(), 0, col.device(), col.name());

    auto do_cummax = [&](auto tag, DataType dt) {
        using T = decltype(tag);
        auto out = Column::create(dt, n, col.device(), col.name());
        const T* src = col.data<T>();
        T* dst = out->data<T>();
        T m = src[0];
        for (size_t i = 0; i < n; ++i) {
            if (src[i] > m) m = src[i];
            dst[i] = m;
        }
        return out;
    };

    if (col.type() == DataType::Float32) return do_cummax(float{}, DataType::Float32);
    else if (col.type() == DataType::Float64) return do_cummax(double{}, DataType::Float64);
    else if (col.type() == DataType::Int32) return do_cummax(int32_t{}, DataType::Int32);
    else if (col.type() == DataType::Int64) return do_cummax(int64_t{}, DataType::Int64);
    else if (col.type() == DataType::UInt8 || col.type() == DataType::Bool) return do_cummax(uint8_t{}, DataType::UInt8);
    throw std::runtime_error("cummax is only supported on numeric columns");
}

// ==============================================================================
// Exponential Weighted Moving (EWM) Kernels
// ==============================================================================
template <typename InT>
static std::shared_ptr<Column> calc_ewm_mean(const Column& col, double alpha, bool adjust, size_t min_periods, bool ignore_na) {
    size_t n = col.size();
    auto out = Column::create(DataType::Float64, n, col.device(), col.name());
    const InT* src = col.data<InT>();
    double* dst = out->data<double>();
    double nan_val = std::numeric_limits<double>::quiet_NaN();

    double w = 1.0 - alpha;
    if (adjust) {
        double s = 0.0;
        double weight_sum = 0.0;
        size_t valid_count = 0;

        for (size_t i = 0; i < n; ++i) {
            double v = static_cast<double>(src[i]);
            if (std::isnan(v)) {
                if (!ignore_na) {
                    s *= w;
                    weight_sum *= w;
                }
                dst[i] = nan_val;
            } else {
                s = s * w + v;
                weight_sum = weight_sum * w + 1.0;
                valid_count++;
                if (valid_count < min_periods) {
                    dst[i] = nan_val;
                } else {
                    dst[i] = s / weight_sum;
                }
            }
        }
    } else {
        double y = 0.0;
        bool has_started = false;
        size_t valid_count = 0;

        for (size_t i = 0; i < n; ++i) {
            double v = static_cast<double>(src[i]);
            if (std::isnan(v)) {
                dst[i] = nan_val;
            } else {
                if (!has_started) {
                    y = v;
                    has_started = true;
                } else {
                    y = (1.0 - alpha) * y + alpha * v;
                }
                valid_count++;
                if (valid_count < min_periods) {
                    dst[i] = nan_val;
                } else {
                    dst[i] = y;
                }
            }
        }
    }
    return out;
}

std::shared_ptr<Column> ewm_mean(const Column& col, double alpha, bool adjust, size_t min_periods, bool ignore_na) {
    if (alpha <= 0.0 || alpha > 1.0) throw std::invalid_argument("alpha must be in (0, 1]");
    if (col.type() == DataType::Float32) return calc_ewm_mean<float>(col, alpha, adjust, min_periods, ignore_na);
    else if (col.type() == DataType::Float64) return calc_ewm_mean<double>(col, alpha, adjust, min_periods, ignore_na);
    else if (col.type() == DataType::Int32) return calc_ewm_mean<int32_t>(col, alpha, adjust, min_periods, ignore_na);
    else if (col.type() == DataType::Int64 || col.type() == DataType::Timestamp) return calc_ewm_mean<int64_t>(col, alpha, adjust, min_periods, ignore_na);
    else if (col.type() == DataType::UInt8 || col.type() == DataType::Bool) return calc_ewm_mean<uint8_t>(col, alpha, adjust, min_periods, ignore_na);
    throw std::runtime_error("ewm_mean is only supported on numeric columns");
}

template <typename InT>
static std::shared_ptr<Column> calc_ewm_var_std(const Column& col, double alpha, bool adjust, bool bias, size_t min_periods, bool ignore_na, bool is_std) {
    size_t n = col.size();
    auto out = Column::create(DataType::Float64, n, col.device(), col.name());
    const InT* src = col.data<InT>();
    double* dst = out->data<double>();
    double nan_val = std::numeric_limits<double>::quiet_NaN();

    (void)adjust;
    double w = 1.0 - alpha;
    double sx = 0.0;
    double sx2 = 0.0;
    double weight_sum = 0.0;
    double weight_sq_sum = 0.0;
    size_t valid_count = 0;

    for (size_t i = 0; i < n; ++i) {
        double v = static_cast<double>(src[i]);
        if (std::isnan(v)) {
            if (!ignore_na) {
                sx *= w;
                sx2 *= w;
                weight_sum *= w;
                weight_sq_sum *= (w * w);
            }
            dst[i] = nan_val;
        } else {
            sx = sx * w + v;
            sx2 = sx2 * w + (v * v);
            weight_sum = weight_sum * w + 1.0;
            weight_sq_sum = weight_sq_sum * (w * w) + 1.0;
            valid_count++;

            if (valid_count < min_periods || (!bias && valid_count < 2)) {
                dst[i] = nan_val;
            } else {
                double mean = sx / weight_sum;
                double mean_sq = sx2 / weight_sum;
                double var = std::max(0.0, mean_sq - mean * mean);

                if (!bias) {
                    double denom = (weight_sum * weight_sum) - weight_sq_sum;
                    if (denom > 1e-15) {
                        var *= (weight_sum * weight_sum) / denom;
                    } else {
                        var = nan_val;
                    }
                }

                if (std::isnan(var)) {
                    dst[i] = nan_val;
                } else if (is_std) {
                    dst[i] = std::sqrt(var);
                } else {
                    dst[i] = var;
                }
            }
        }
    }
    return out;
}

std::shared_ptr<Column> ewm_var(const Column& col, double alpha, bool adjust, bool bias, size_t min_periods, bool ignore_na) {
    if (alpha <= 0.0 || alpha > 1.0) throw std::invalid_argument("alpha must be in (0, 1]");
    if (col.type() == DataType::Float32) return calc_ewm_var_std<float>(col, alpha, adjust, bias, min_periods, ignore_na, false);
    else if (col.type() == DataType::Float64) return calc_ewm_var_std<double>(col, alpha, adjust, bias, min_periods, ignore_na, false);
    else if (col.type() == DataType::Int32) return calc_ewm_var_std<int32_t>(col, alpha, adjust, bias, min_periods, ignore_na, false);
    else if (col.type() == DataType::Int64 || col.type() == DataType::Timestamp) return calc_ewm_var_std<int64_t>(col, alpha, adjust, bias, min_periods, ignore_na, false);
    else if (col.type() == DataType::UInt8 || col.type() == DataType::Bool) return calc_ewm_var_std<uint8_t>(col, alpha, adjust, bias, min_periods, ignore_na, false);
    throw std::runtime_error("ewm_var is only supported on numeric columns");
}

std::shared_ptr<Column> ewm_std(const Column& col, double alpha, bool adjust, bool bias, size_t min_periods, bool ignore_na) {
    if (alpha <= 0.0 || alpha > 1.0) throw std::invalid_argument("alpha must be in (0, 1]");
    if (col.type() == DataType::Float32) return calc_ewm_var_std<float>(col, alpha, adjust, bias, min_periods, ignore_na, true);
    else if (col.type() == DataType::Float64) return calc_ewm_var_std<double>(col, alpha, adjust, bias, min_periods, ignore_na, true);
    else if (col.type() == DataType::Int32) return calc_ewm_var_std<int32_t>(col, alpha, adjust, bias, min_periods, ignore_na, true);
    else if (col.type() == DataType::Int64 || col.type() == DataType::Timestamp) return calc_ewm_var_std<int64_t>(col, alpha, adjust, bias, min_periods, ignore_na, true);
    else if (col.type() == DataType::UInt8 || col.type() == DataType::Bool) return calc_ewm_var_std<uint8_t>(col, alpha, adjust, bias, min_periods, ignore_na, true);
    throw std::runtime_error("ewm_std is only supported on numeric columns");
}

// ==============================================================================
// Quantile & Rolling Quantile Kernels
// ==============================================================================
static double interpolate_quantile(const double* sorted_vals, size_t m, double q, const std::string& interpolation) {
    if (m == 0) return std::numeric_limits<double>::quiet_NaN();
    if (m == 1) return sorted_vals[0];

    double pos = q * static_cast<double>(m - 1);
    size_t idx_lower = static_cast<size_t>(std::floor(pos));
    size_t idx_upper = static_cast<size_t>(std::ceil(pos));
    if (idx_lower >= m) idx_lower = m - 1;
    if (idx_upper >= m) idx_upper = m - 1;

    double frac = pos - std::floor(pos);

    if (interpolation == "lower") {
        return sorted_vals[idx_lower];
    } else if (interpolation == "higher") {
        return sorted_vals[idx_upper];
    } else if (interpolation == "midpoint") {
        return 0.5 * (sorted_vals[idx_lower] + sorted_vals[idx_upper]);
    } else if (interpolation == "nearest") {
        return (frac < 0.5) ? sorted_vals[idx_lower] : sorted_vals[idx_upper];
    } else { // "linear" default
        return sorted_vals[idx_lower] + frac * (sorted_vals[idx_upper] - sorted_vals[idx_lower]);
    }
}

double quantile(const Column& col, double q, const std::string& interpolation) {
    if (q < 0.0 || q > 1.0) throw std::invalid_argument("quantile q must be between 0.0 and 1.0");
    size_t n = col.size();
    if (n == 0) return std::numeric_limits<double>::quiet_NaN();

    std::vector<double> vals;
    vals.reserve(n);

    auto extract_vals = [&](auto in_tag) {
        using T = decltype(in_tag);
        const T* src = col.data<T>();
        for (size_t i = 0; i < n; ++i) {
            double v = static_cast<double>(src[i]);
            if (!std::isnan(v)) vals.push_back(v);
        }
    };

    if (col.type() == DataType::Float32) extract_vals(float{});
    else if (col.type() == DataType::Float64) extract_vals(double{});
    else if (col.type() == DataType::Int32) extract_vals(int32_t{});
    else if (col.type() == DataType::Int64 || col.type() == DataType::Timestamp) extract_vals(int64_t{});
    else if (col.type() == DataType::UInt8 || col.type() == DataType::Bool) extract_vals(uint8_t{});
    else throw std::runtime_error("quantile is only supported on numeric columns");

    if (vals.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(vals.begin(), vals.end());
    return interpolate_quantile(vals.data(), vals.size(), q, interpolation);
}

template <typename InT>
static std::shared_ptr<Column> calc_rolling_quantile(const Column& col, size_t window, double q, size_t min_periods, const std::string& interpolation) {
    size_t n = col.size();
    if (min_periods == 0) min_periods = window;
    auto out = Column::create(DataType::Float64, n, col.device(), col.name());
    const InT* src = col.data<InT>();
    double* dst = out->data<double>();
    double nan_val = std::numeric_limits<double>::quiet_NaN();

    std::vector<double> win;
    win.reserve(window + 1);

    for (size_t i = 0; i < n; ++i) {
        double v = static_cast<double>(src[i]);
        if (!std::isnan(v)) {
            auto it = std::lower_bound(win.begin(), win.end(), v);
            win.insert(it, v);
        }

        if (i >= window) {
            double old_v = static_cast<double>(src[i - window]);
            if (!std::isnan(old_v)) {
                auto it = std::lower_bound(win.begin(), win.end(), old_v);
                if (it != win.end() && *it == old_v) {
                    win.erase(it);
                }
            }
        }

        if (win.size() < min_periods) {
            dst[i] = nan_val;
        } else {
            dst[i] = interpolate_quantile(win.data(), win.size(), q, interpolation);
        }
    }
    return out;
}

std::shared_ptr<Column> rolling_quantile(const Column& col, size_t window, double quantile, size_t min_periods, const std::string& interpolation) {
    if (window == 0) throw std::invalid_argument("Window size must be greater than 0");
    if (quantile < 0.0 || quantile > 1.0) throw std::invalid_argument("quantile must be between 0.0 and 1.0");

    if (col.type() == DataType::Float32) return calc_rolling_quantile<float>(col, window, quantile, min_periods, interpolation);
    else if (col.type() == DataType::Float64) return calc_rolling_quantile<double>(col, window, quantile, min_periods, interpolation);
    else if (col.type() == DataType::Int32) return calc_rolling_quantile<int32_t>(col, window, quantile, min_periods, interpolation);
    else if (col.type() == DataType::Int64 || col.type() == DataType::Timestamp) return calc_rolling_quantile<int64_t>(col, window, quantile, min_periods, interpolation);
    else if (col.type() == DataType::UInt8 || col.type() == DataType::Bool) return calc_rolling_quantile<uint8_t>(col, window, quantile, min_periods, interpolation);
    throw std::runtime_error("rolling_quantile is only supported on numeric columns");
}

} // namespace window
} // namespace openkl
