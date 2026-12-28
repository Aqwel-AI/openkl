#include "cpu_engine.hpp"
#include "remainder.hpp"
#include "reduction_executor.hpp"
#include "openkl/device/profiler.hpp"
#include "openkl/analytics/relational.hpp"
#include "openkl/core/nulls.hpp"
#include <type_traits>
#include <cmath>
#include <limits>
#include <algorithm>
#include <stdexcept>
#include <vector>
#include <cstring>
#include <future>
#include <thread>

namespace openkl {
namespace cpu {

// Scalar and binary arithmetic retain explicit validity, even when the
// underlying stored value of a null slot happens to be a valid numeric value.
static void arithmetic_validity(Column& output, const Column& left, const Column* right = nullptr) {
    if (!left.has_nulls() && (!right || !right->has_nulls())) return;
    auto bitmap = nulls::create_null_bitmap(left.size(), true, DeviceType::CPU);
    for (size_t i = 0; i < left.size(); ++i)
        nulls::set_null_bit(bitmap->as<uint8_t>(), i,
            !nulls::is_null(left, i) && (!right || !nulls::is_null(*right, i)));
    output.set_null_bitmap(std::move(bitmap));
}

// ==============================================================================
// Reductions & Statistics
// ==============================================================================

void set_reduction_threads(size_t threads) {
    if (!threads || threads > 8) throw std::invalid_argument("Reduction threads must be between 1 and 8");
    detail::reduction_threads.store(threads);
}
size_t get_reduction_threads() { return detail::reduction_threads.load(); }
void set_reduction_threshold(size_t elements) {
    if (!elements) throw std::invalid_argument("Reduction threshold must be positive");
    detail::reduction_threshold.store(elements);
}
size_t get_reduction_threshold() { return detail::reduction_threshold.load(); }

namespace {
template<class F> double numeric_column(const Column& col, F fn) {
    switch (col.type()) {
        case DataType::Float32: return fn(col.data<float>());
        case DataType::Float64: return fn(col.data<double>());
        case DataType::Int32: return fn(col.data<int32_t>());
        case DataType::Int64: return fn(col.data<int64_t>());
        case DataType::UInt8:
        case DataType::Bool: return fn(col.data<uint8_t>());
        default: throw std::runtime_error("Unsupported data type for CPU reduction");
    }
}
#if defined(__SIZEOF_INT128__)
using IntegerAccumulator = __int128_t;
#else
using IntegerAccumulator = long double;
#endif
// Null bitmaps use Arrow validity bits. Reductions skip invalid payloads;
// floating NaNs in valid entries retain normal (propagating) numeric semantics.
std::shared_ptr<Column> compact_nullable(const Column& col) {
    if (!col.has_nulls()) return {};
    if (col.type() != DataType::Float32 && col.type() != DataType::Float64 &&
        col.type() != DataType::Int32 && col.type() != DataType::Int64 &&
        col.type() != DataType::UInt8 && col.type() != DataType::Bool)
        throw std::runtime_error("Unsupported nullable dtype for CPU reduction");
    size_t required = col.size() / 8 + (col.size() % 8 != 0);
    if (col.null_bitmap()->size() < required) throw std::invalid_argument("Null bitmap is shorter than the column");
    const uint8_t* bitmap = col.null_bitmap()->as<uint8_t>();
    auto valid = [&](size_t i) { return (bitmap[i / 8] & (1u << (i % 8))) != 0; };
    size_t count = 0;
    for (size_t i = 0; i < col.size(); ++i) count += valid(i);
    if (count == col.size()) return {};
    auto output = Column::create(col.type(), count, DeviceType::CPU);
    const char* source = static_cast<const char*>(col.buffer()->data());
    char* target = static_cast<char*>(output->buffer()->data());
    size_t width = data_type_size(col.type()), index = 0;
    for (size_t i = 0; i < col.size(); ++i) if (valid(i)) {
        std::memcpy(target + index * width, source + i * width, width);
        ++index;
    }
    return output;
}
struct Moments { size_t count = 0; long double mean = 0, m2 = 0; };
}

double sum(const Column& col) {
    if (auto valid = compact_nullable(col)) return sum(*valid);
    std::optional<ScopedOperationProfile> profile;
    if (DeviceProfiler::instance().is_active()) profile.emplace("sum", col.type(), DeviceType::CPU, col.size());
    if (!col.size()) return 0;
    return numeric_column(col, [&](const auto* p) -> double {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(p)>>;
        using Acc = std::conditional_t<std::is_floating_point_v<T>, double, IntegerAccumulator>;
        auto partials = detail::chunks(col.size(), [&](size_t begin, size_t end) {
            Acc total = 0;
#if defined(__clang__)
            #pragma clang loop vectorize(enable)
#endif
            for (size_t i = begin; i < end; ++i) total += p[i];
            return total;
        });
        Acc total = 0;
        for (auto partial : partials) total += partial;
        return static_cast<double>(total);
    });
}

double mean(const Column& col) {
    if (auto valid = compact_nullable(col)) return mean(*valid);
    std::optional<ScopedOperationProfile> profile;
    if (DeviceProfiler::instance().is_active()) profile.emplace("mean", col.type(), DeviceType::CPU, col.size());
    return col.size() ? sum(col) / static_cast<double>(col.size()) : 0;
}

template<bool Minimum> double extremum(const Column& col) {
    if (!col.size()) return std::numeric_limits<double>::quiet_NaN();
    return numeric_column(col, [&](const auto* p) -> double {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(p)>>;
        auto partials = detail::chunks(col.size(), [&](size_t begin, size_t end) {
            T value = p[begin];
            for (size_t i = begin; i < end; ++i) {
                if constexpr (std::is_floating_point_v<T>) if (std::isnan(p[i])) return p[i];
                if (Minimum ? p[i] < value : p[i] > value) value = p[i];
            }
            return value;
        });
        T value = partials[0];
        for (T partial : partials) {
            if constexpr (std::is_floating_point_v<T>) if (std::isnan(partial)) return partial;
            if (Minimum ? partial < value : partial > value) value = partial;
        }
        return static_cast<double>(value);
    });
}
double min(const Column& col) {
    if (auto valid = compact_nullable(col)) return min(*valid);
    std::optional<ScopedOperationProfile> profile;
    if (DeviceProfiler::instance().is_active()) profile.emplace("min", col.type(), DeviceType::CPU, col.size()); return extremum<true>(col); }
double max(const Column& col) {
    if (auto valid = compact_nullable(col)) return max(*valid);
    std::optional<ScopedOperationProfile> profile;
    if (DeviceProfiler::instance().is_active()) profile.emplace("max", col.type(), DeviceType::CPU, col.size()); return extremum<false>(col); }

double var(const Column& col, size_t ddof) {
    if (auto valid = compact_nullable(col)) return var(*valid, ddof);
    std::optional<ScopedOperationProfile> profile;
    if (DeviceProfiler::instance().is_active()) profile.emplace("var", col.type(), DeviceType::CPU, col.size());
    if (col.size() <= ddof) return std::numeric_limits<double>::quiet_NaN();
    return numeric_column(col, [&](const auto* p) -> double {
        // A common origin keeps high-offset inputs stable across all chunks.
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(p)>>;
        auto shifted = [&](size_t i) -> long double {
            if constexpr (std::is_integral_v<T>)
                return static_cast<long double>(static_cast<IntegerAccumulator>(p[i]) - static_cast<IntegerAccumulator>(p[0]));
            else return static_cast<long double>(p[i]) - static_cast<long double>(p[0]);
        };
        auto partials = detail::chunks(col.size(), [&](size_t begin, size_t end) {
            Moments m;
            m.count = end - begin;
            long double total = 0;
#if defined(__clang__)
            #pragma clang loop vectorize(enable)
#endif
            for (size_t i = begin; i < end; ++i) total += shifted(i);
            m.mean = total / m.count;
            long double square_total = 0;
#if defined(__clang__)
            #pragma clang loop vectorize(enable)
#endif
            for (size_t i = begin; i < end; ++i) {
                long double delta = shifted(i) - m.mean;
                square_total += delta * delta;
            }
            m.m2 = square_total;
            return m;
        });
        Moments total;
        for (auto m : partials) {
            if (!total.count) { total = m; continue; }
            long double delta = m.mean - total.mean;
            size_t count = total.count + m.count;
            total.m2 += m.m2 + delta * delta * (static_cast<long double>(total.count) / count) * m.count;
            total.mean += delta * (static_cast<long double>(m.count) / count);
            total.count = count;
        }
        return static_cast<double>(total.m2 / (total.count - ddof));
    });
}

double std(const Column& col, size_t ddof) {
    if (auto valid = compact_nullable(col)) return std(*valid, ddof);
    std::optional<ScopedOperationProfile> profile;
    if (DeviceProfiler::instance().is_active()) profile.emplace("std", col.type(), DeviceType::CPU, col.size()); return std::sqrt(var(col, ddof)); }

// ==============================================================================
// Unary Math Functions
// ==============================================================================

std::shared_ptr<Column> abs(const Column& col) {
    size_t n = col.size();
    auto out = Column::create(col.type(), n, DeviceType::CPU, col.name() + "_abs");

    switch (col.type()) {
        case DataType::Float32: {
            const float* pi = col.data<float>();
            float* po = out->data<float>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = std::abs(pi[i]);
            break;
        }
        case DataType::Float64: {
            const double* pi = col.data<double>();
            double* po = out->data<double>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = std::abs(pi[i]);
            break;
        }
        case DataType::Int32: {
            const int32_t* pi = col.data<int32_t>();
            int32_t* po = out->data<int32_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = std::abs(pi[i]);
            break;
        }
        case DataType::Int64: {
            const int64_t* pi = col.data<int64_t>();
            int64_t* po = out->data<int64_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = std::abs(pi[i]);
            break;
        }
        case DataType::UInt8:
        case DataType::Bool: {
            const uint8_t* pi = col.data<uint8_t>();
            uint8_t* po = out->data<uint8_t>();
            for (size_t i = 0; i < n; ++i) po[i] = pi[i];
            break;
        }
        default:
            throw std::runtime_error("Unsupported data type for CPU abs");
    }
    return out;
}

std::shared_ptr<Column> sqrt(const Column& col) {
    size_t n = col.size();
    DataType out_type = (col.type() == DataType::Float32) ? DataType::Float32 : DataType::Float64;
    auto out = Column::create(out_type, n, DeviceType::CPU, col.name() + "_sqrt");

    if (col.type() == DataType::Float32) {
        const float* pi = col.data<float>();
        float* po = out->data<float>();
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < n; ++i) po[i] = std::sqrt(pi[i]);
    } else if (col.type() == DataType::Float64) {
        const double* pi = col.data<double>();
        double* po = out->data<double>();
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < n; ++i) po[i] = std::sqrt(pi[i]);
    } else if (col.type() == DataType::Int32) {
        const int32_t* pi = col.data<int32_t>();
        double* po = out->data<double>();
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < n; ++i) po[i] = std::sqrt(static_cast<double>(pi[i]));
    } else if (col.type() == DataType::Int64) {
        const int64_t* pi = col.data<int64_t>();
        double* po = out->data<double>();
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < n; ++i) po[i] = std::sqrt(static_cast<double>(pi[i]));
    } else {
        throw std::runtime_error("Unsupported data type for CPU sqrt");
    }
    return out;
}

std::shared_ptr<Column> exp(const Column& col) {
    size_t n = col.size();
    DataType out_type = (col.type() == DataType::Float32) ? DataType::Float32 : DataType::Float64;
    auto out = Column::create(out_type, n, DeviceType::CPU, col.name() + "_exp");

    if (col.type() == DataType::Float32) {
        const float* pi = col.data<float>();
        float* po = out->data<float>();
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < n; ++i) po[i] = std::exp(pi[i]);
    } else if (col.type() == DataType::Float64) {
        const double* pi = col.data<double>();
        double* po = out->data<double>();
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < n; ++i) po[i] = std::exp(pi[i]);
    } else if (col.type() == DataType::Int32) {
        const int32_t* pi = col.data<int32_t>();
        double* po = out->data<double>();
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < n; ++i) po[i] = std::exp(static_cast<double>(pi[i]));
    } else if (col.type() == DataType::Int64) {
        const int64_t* pi = col.data<int64_t>();
        double* po = out->data<double>();
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < n; ++i) po[i] = std::exp(static_cast<double>(pi[i]));
    } else {
        throw std::runtime_error("Unsupported data type for CPU exp");
    }
    return out;
}

std::shared_ptr<Column> log(const Column& col) {
    size_t n = col.size();
    DataType out_type = (col.type() == DataType::Float32) ? DataType::Float32 : DataType::Float64;
    auto out = Column::create(out_type, n, DeviceType::CPU, col.name() + "_log");

    if (col.type() == DataType::Float32) {
        const float* pi = col.data<float>();
        float* po = out->data<float>();
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < n; ++i) po[i] = std::log(pi[i]);
    } else if (col.type() == DataType::Float64) {
        const double* pi = col.data<double>();
        double* po = out->data<double>();
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < n; ++i) po[i] = std::log(pi[i]);
    } else if (col.type() == DataType::Int32) {
        const int32_t* pi = col.data<int32_t>();
        double* po = out->data<double>();
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < n; ++i) po[i] = std::log(static_cast<double>(pi[i]));
    } else if (col.type() == DataType::Int64) {
        const int64_t* pi = col.data<int64_t>();
        double* po = out->data<double>();
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < n; ++i) po[i] = std::log(static_cast<double>(pi[i]));
    } else {
        throw std::runtime_error("Unsupported data type for CPU log");
    }
    return out;
}

// ==============================================================================
// Cumulative Operations
// ==============================================================================

std::shared_ptr<Column> cumsum(const Column& col) {
    size_t n = col.size();
    auto out = Column::create(col.type(), n, DeviceType::CPU, col.name() + "_cumsum");
    if (n == 0) return out;

    switch (col.type()) {
        case DataType::Float32: {
            const float* pi = col.data<float>();
            float* po = out->data<float>();
            float running = 0.0f;
            for (size_t i = 0; i < n; ++i) {
                running += pi[i];
                po[i] = running;
            }
            break;
        }
        case DataType::Float64: {
            const double* pi = col.data<double>();
            double* po = out->data<double>();
            double running = 0.0;
            for (size_t i = 0; i < n; ++i) {
                running += pi[i];
                po[i] = running;
            }
            break;
        }
        case DataType::Int32: {
            const int32_t* pi = col.data<int32_t>();
            int32_t* po = out->data<int32_t>();
            int32_t running = 0;
            for (size_t i = 0; i < n; ++i) {
                running += pi[i];
                po[i] = running;
            }
            break;
        }
        case DataType::Int64: {
            const int64_t* pi = col.data<int64_t>();
            int64_t* po = out->data<int64_t>();
            int64_t running = 0;
            for (size_t i = 0; i < n; ++i) {
                running += pi[i];
                po[i] = running;
            }
            break;
        }
        default:
            throw std::runtime_error("Unsupported data type for CPU cumsum");
    }
    return out;
}

// ==============================================================================
// Binary Arithmetic: Add, Subtract, Multiply, Divide, Modulo, Power
// ==============================================================================

template <typename Op>
static std::shared_ptr<Column> binary_op(const Column& a, const Column& b, const std::string& name_suffix, Op op) {
    if (a.size() != b.size()) {
        throw std::runtime_error("Column size mismatch for binary operation");
    }
    if (a.type() != b.type()) {
        throw std::runtime_error("Column type mismatch for binary operation");
    }

    size_t n = a.size();
    auto out = Column::create(a.type(), n, DeviceType::CPU, a.name() + name_suffix);

    switch (a.type()) {
        case DataType::Float32: {
            const float* pa = a.data<float>();
            const float* pb = b.data<float>();
            float* po = out->data<float>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = op(pa[i], pb[i]);
            break;
        }
        case DataType::Float64: {
            const double* pa = a.data<double>();
            const double* pb = b.data<double>();
            double* po = out->data<double>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = op(pa[i], pb[i]);
            break;
        }
        case DataType::Int32: {
            const int32_t* pa = a.data<int32_t>();
            const int32_t* pb = b.data<int32_t>();
            int32_t* po = out->data<int32_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = op(pa[i], pb[i]);
            break;
        }
        case DataType::Int64: {
            const int64_t* pa = a.data<int64_t>();
            const int64_t* pb = b.data<int64_t>();
            int64_t* po = out->data<int64_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = op(pa[i], pb[i]);
            break;
        }
        default:
            throw std::runtime_error("Unsupported data type for CPU binary operation");
    }
    arithmetic_validity(*out, a, &b);
    return out;
}

std::shared_ptr<Column> add(const Column& a, const Column& b) {
    return binary_op(a, b, "_add", [](auto x, auto y) { return x + y; });
}

std::shared_ptr<Column> subtract(const Column& a, const Column& b) {
    return binary_op(a, b, "_sub", [](auto x, auto y) { return x - y; });
}

std::shared_ptr<Column> multiply(const Column& a, const Column& b) {
    return binary_op(a, b, "_mul", [](auto x, auto y) { return x * y; });
}

std::shared_ptr<Column> divide(const Column& a, const Column& b) {
    if (a.size() != b.size()) throw std::runtime_error("Column size mismatch for divide");
    size_t n = a.size();

    // Floating-point division preserves float32 or promotes to float64
    DataType out_type = (a.type() == DataType::Float32 && b.type() == DataType::Float32)
                            ? DataType::Float32
                            : DataType::Float64;
    auto out = Column::create(out_type, n, DeviceType::CPU, a.name() + "_div");

    if (out_type == DataType::Float32) {
        const float* pa = a.data<float>();
        const float* pb = b.data<float>();
        float* po = out->data<float>();
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < n; ++i) po[i] = pa[i] / pb[i];
    } else {
        auto get_val = [](const Column& c, size_t idx) -> double {
            switch (c.type()) {
                case DataType::Float32: return static_cast<double>(c.data<float>()[idx]);
                case DataType::Float64: return c.data<double>()[idx];
                case DataType::Int32:   return static_cast<double>(c.data<int32_t>()[idx]);
                case DataType::Int64:   return static_cast<double>(c.data<int64_t>()[idx]);
                default: return 0.0;
            }
        };
        double* po = out->data<double>();
        for (size_t i = 0; i < n; ++i) po[i] = get_val(a, i) / get_val(b, i);
    }
    arithmetic_validity(*out, a, &b);
    return out;
}

std::shared_ptr<Column> modulo(const Column& a, const Column& b) {
    if (a.size() != b.size()) throw std::runtime_error("Column size mismatch for modulo");
    if (a.type() != b.type()) throw std::invalid_argument("CPU modulo requires matching dtypes");
    size_t n = a.size();
    auto out = Column::create(a.type(), n, DeviceType::CPU, a.name() + "_mod");

    switch (a.type()) {
        case DataType::Float32: {
            const float* pa = a.data<float>();
            const float* pb = b.data<float>();
            float* po = out->data<float>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) {
                float y = pb[i];
                po[i] = floor_remainder(pa[i], y);
            }
            break;
        }
        case DataType::Float64: {
            const double* pa = a.data<double>();
            const double* pb = b.data<double>();
            double* po = out->data<double>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) {
                double y = pb[i];
                po[i] = floor_remainder(pa[i], y);
            }
            break;
        }
        case DataType::Int32: {
            const int32_t* pa = a.data<int32_t>();
            const int32_t* pb = b.data<int32_t>();
            int32_t* po = out->data<int32_t>();
            for (size_t i = 0; i < n; ++i) {
                int32_t y = pb[i];
                po[i] = floor_remainder(pa[i], y);
            }
            break;
        }
        case DataType::Int64: {
            const int64_t* pa = a.data<int64_t>();
            const int64_t* pb = b.data<int64_t>();
            int64_t* po = out->data<int64_t>();
            for (size_t i = 0; i < n; ++i) {
                int64_t y = pb[i];
                po[i] = floor_remainder(pa[i], y);
            }
            break;
        }
        default:
            throw std::runtime_error("Unsupported data type for CPU modulo");
    }
    arithmetic_validity(*out, a, &b);
    return out;
}

std::shared_ptr<Column> power(const Column& a, const Column& b) {
    if (a.size() != b.size()) throw std::runtime_error("Column size mismatch for power");
    size_t n = a.size();
    DataType out_type = (a.type() == DataType::Float32 && b.type() == DataType::Float32)
                            ? DataType::Float32
                            : DataType::Float64;
    auto out = Column::create(out_type, n, DeviceType::CPU, a.name() + "_pow");

    if (out_type == DataType::Float32) {
        const float* pa = a.data<float>();
        const float* pb = b.data<float>();
        float* po = out->data<float>();
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < n; ++i) po[i] = std::pow(pa[i], pb[i]);
    } else {
        auto get_val = [](const Column& c, size_t idx) -> double {
            switch (c.type()) {
                case DataType::Float32: return static_cast<double>(c.data<float>()[idx]);
                case DataType::Float64: return c.data<double>()[idx];
                case DataType::Int32:   return static_cast<double>(c.data<int32_t>()[idx]);
                case DataType::Int64:   return static_cast<double>(c.data<int64_t>()[idx]);
                default: return 0.0;
            }
        };
        double* po = out->data<double>();
        for (size_t i = 0; i < n; ++i) po[i] = std::pow(get_val(a, i), get_val(b, i));
    }
    arithmetic_validity(*out, a, &b);
    return out;
}

// ==============================================================================
// Scalar Arithmetic
// ==============================================================================

std::shared_ptr<Column> add_scalar(const Column& col, double scalar) {
    size_t n = col.size();
    auto out = Column::create(col.type(), n, DeviceType::CPU, col.name());

    switch (col.type()) {
        case DataType::Float32: {
            const float* pi = col.data<float>();
            float* po = out->data<float>();
            float s = static_cast<float>(scalar);
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = pi[i] + s;
            break;
        }
        case DataType::Float64: {
            const double* pi = col.data<double>();
            double* po = out->data<double>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = pi[i] + scalar;
            break;
        }
        case DataType::Int32: {
            const int32_t* pi = col.data<int32_t>();
            int32_t* po = out->data<int32_t>();
            int32_t s = static_cast<int32_t>(scalar);
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = pi[i] + s;
            break;
        }
        case DataType::Int64: {
            const int64_t* pi = col.data<int64_t>();
            int64_t* po = out->data<int64_t>();
            int64_t s = static_cast<int64_t>(scalar);
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = pi[i] + s;
            break;
        }
        default:
            throw std::runtime_error("Unsupported data type for CPU add_scalar");
    }
    arithmetic_validity(*out, col);
    return out;
}

std::shared_ptr<Column> subtract_scalar(const Column& col, double scalar) {
    return add_scalar(col, -scalar);
}

std::shared_ptr<Column> rsubtract_scalar(const Column& col, double scalar) {
    size_t n = col.size();
    auto out = Column::create(col.type(), n, DeviceType::CPU, col.name());

    switch (col.type()) {
        case DataType::Float32: {
            const float* pi = col.data<float>();
            float* po = out->data<float>();
            float s = static_cast<float>(scalar);
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = s - pi[i];
            break;
        }
        case DataType::Float64: {
            const double* pi = col.data<double>();
            double* po = out->data<double>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = scalar - pi[i];
            break;
        }
        case DataType::Int32: {
            const int32_t* pi = col.data<int32_t>();
            int32_t* po = out->data<int32_t>();
            int32_t s = static_cast<int32_t>(scalar);
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = s - pi[i];
            break;
        }
        case DataType::Int64: {
            const int64_t* pi = col.data<int64_t>();
            int64_t* po = out->data<int64_t>();
            int64_t s = static_cast<int64_t>(scalar);
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = s - pi[i];
            break;
        }
        default:
            throw std::runtime_error("Unsupported data type for CPU rsubtract_scalar");
    }
    arithmetic_validity(*out, col);
    return out;
}

std::shared_ptr<Column> multiply_scalar(const Column& col, double scalar) {
    size_t n = col.size();
    auto out = Column::create(col.type(), n, DeviceType::CPU, col.name());

    switch (col.type()) {
        case DataType::Float32: {
            const float* pi = col.data<float>();
            float* po = out->data<float>();
            float s = static_cast<float>(scalar);
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = pi[i] * s;
            break;
        }
        case DataType::Float64: {
            const double* pi = col.data<double>();
            double* po = out->data<double>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = pi[i] * scalar;
            break;
        }
        case DataType::Int32: {
            const int32_t* pi = col.data<int32_t>();
            int32_t* po = out->data<int32_t>();
            int32_t s = static_cast<int32_t>(scalar);
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = pi[i] * s;
            break;
        }
        case DataType::Int64: {
            const int64_t* pi = col.data<int64_t>();
            int64_t* po = out->data<int64_t>();
            int64_t s = static_cast<int64_t>(scalar);
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = pi[i] * s;
            break;
        }
        default:
            throw std::runtime_error("Unsupported data type for CPU multiply_scalar");
    }
    arithmetic_validity(*out, col);
    return out;
}

std::shared_ptr<Column> divide_scalar(const Column& col, double scalar) {
    size_t n = col.size();
    DataType out_type = (col.type() == DataType::Float32) ? DataType::Float32 : DataType::Float64;
    auto out = Column::create(out_type, n, DeviceType::CPU, col.name());

    if (col.type() == DataType::Float32) {
        const float* pi = col.data<float>();
        float* po = out->data<float>();
        float s = static_cast<float>(scalar);
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < n; ++i) po[i] = pi[i] / s;
    } else {
        double* po = out->data<double>();
        if (col.type() == DataType::Float64) {
            const double* pi = col.data<double>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = pi[i] / scalar;
        } else if (col.type() == DataType::Int32) {
            const int32_t* pi = col.data<int32_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = static_cast<double>(pi[i]) / scalar;
        } else if (col.type() == DataType::Int64) {
            const int64_t* pi = col.data<int64_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = static_cast<double>(pi[i]) / scalar;
        }
    }
    arithmetic_validity(*out, col);
    return out;
}

std::shared_ptr<Column> rdivide_scalar(const Column& col, double scalar) {
    size_t n = col.size();
    DataType out_type = (col.type() == DataType::Float32) ? DataType::Float32 : DataType::Float64;
    auto out = Column::create(out_type, n, DeviceType::CPU, col.name());

    if (col.type() == DataType::Float32) {
        const float* pi = col.data<float>();
        float* po = out->data<float>();
        float s = static_cast<float>(scalar);
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < n; ++i) po[i] = s / pi[i];
    } else {
        double* po = out->data<double>();
        if (col.type() == DataType::Float64) {
            const double* pi = col.data<double>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = scalar / pi[i];
        } else if (col.type() == DataType::Int32) {
            const int32_t* pi = col.data<int32_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = scalar / static_cast<double>(pi[i]);
        } else if (col.type() == DataType::Int64) {
            const int64_t* pi = col.data<int64_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = scalar / static_cast<double>(pi[i]);
        }
    }
    arithmetic_validity(*out, col);
    return out;
}

std::shared_ptr<Column> modulo_scalar(const Column& col, double scalar) {
    size_t n = col.size();
    auto out = Column::create(col.type(), n, DeviceType::CPU, col.name());

    if (col.type() == DataType::Int32 || col.type() == DataType::Int64) {
        const double bound = col.type() == DataType::Int32 ? 0x1p31 : 0x1p63;
        if (!std::isfinite(scalar) || scalar < -bound || scalar >= bound || std::trunc(scalar) != scalar)
            throw std::invalid_argument("Integer modulo requires a representable integral divisor");
    }
    switch (col.type()) {
        case DataType::Float32: {
            const float* pi = col.data<float>();
            float* po = out->data<float>();
            float s = static_cast<float>(scalar);
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) {
                po[i] = floor_remainder(pi[i], s);
            }
            break;
        }
        case DataType::Float64: {
            const double* pi = col.data<double>();
            double* po = out->data<double>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) {
                po[i] = floor_remainder(pi[i], scalar);
            }
            break;
        }
        case DataType::Int32: {
            const int32_t* pi = col.data<int32_t>();
            int32_t* po = out->data<int32_t>();
            int32_t s = static_cast<int32_t>(scalar);
            for (size_t i = 0; i < n; ++i) {
                po[i] = floor_remainder(pi[i], s);
            }
            break;
        }
        case DataType::Int64: {
            const int64_t* pi = col.data<int64_t>();
            int64_t* po = out->data<int64_t>();
            int64_t s = static_cast<int64_t>(scalar);
            for (size_t i = 0; i < n; ++i) {
                po[i] = floor_remainder(pi[i], s);
            }
            break;
        }
        default:
            throw std::runtime_error("Unsupported data type for CPU modulo_scalar");
    }
    arithmetic_validity(*out, col);
    return out;
}

std::shared_ptr<Column> power_scalar(const Column& col, double scalar) {
    size_t n = col.size();
    DataType out_type = (col.type() == DataType::Float32) ? DataType::Float32 : DataType::Float64;
    auto out = Column::create(out_type, n, DeviceType::CPU, col.name() + "_pow");

    if (col.type() == DataType::Float32) {
        const float* pi = col.data<float>();
        float* po = out->data<float>();
        float s = static_cast<float>(scalar);
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < n; ++i) po[i] = std::pow(pi[i], s);
    } else {
        double* po = out->data<double>();
        if (col.type() == DataType::Float64) {
            const double* pi = col.data<double>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = std::pow(pi[i], scalar);
        } else if (col.type() == DataType::Int32) {
            const int32_t* pi = col.data<int32_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = std::pow(static_cast<double>(pi[i]), scalar);
        } else if (col.type() == DataType::Int64) {
            const int64_t* pi = col.data<int64_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = std::pow(static_cast<double>(pi[i]), scalar);
        }
    }
    arithmetic_validity(*out, col);
    return out;
}

std::shared_ptr<Column> rpower_scalar(const Column& col, double scalar) {
    size_t n = col.size();
    DataType out_type = (col.type() == DataType::Float32) ? DataType::Float32 : DataType::Float64;
    auto out = Column::create(out_type, n, DeviceType::CPU, col.name() + "_rpow");

    if (col.type() == DataType::Float32) {
        const float* pi = col.data<float>();
        float* po = out->data<float>();
        float s = static_cast<float>(scalar);
        #pragma clang loop vectorize(enable)
        for (size_t i = 0; i < n; ++i) po[i] = std::pow(s, pi[i]);
    } else {
        double* po = out->data<double>();
        if (col.type() == DataType::Float64) {
            const double* pi = col.data<double>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = std::pow(scalar, pi[i]);
        } else if (col.type() == DataType::Int32) {
            const int32_t* pi = col.data<int32_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = std::pow(scalar, static_cast<double>(pi[i]));
        } else if (col.type() == DataType::Int64) {
            const int64_t* pi = col.data<int64_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = std::pow(scalar, static_cast<double>(pi[i]));
        }
    }
    arithmetic_validity(*out, col);
    return out;
}

// ==============================================================================
// Comparisons (Scalar & Binary)
// ==============================================================================

// Preserve explicit nullable inputs in comparison masks. Unknown predicate
// values are false for filtering, while validity remains available to callers.
static void comparison_validity(Column& out, const Column& left, const Column* right = nullptr) {
    if (!left.has_nulls() && (!right || !right->has_nulls())) return;
    auto bitmap = nulls::create_null_bitmap(left.size(), true, DeviceType::CPU);
    for (size_t i = 0; i < left.size(); ++i) {
        const bool valid = !nulls::is_null(left, i) && (!right || !nulls::is_null(*right, i));
        nulls::set_null_bit(bitmap->as<uint8_t>(), i, valid);
        if (!valid) out.data<uint8_t>()[i] = 0;
    }
    out.set_null_bitmap(std::move(bitmap));
}

template <typename Pred>
static std::shared_ptr<Column> compare_scalar_impl(const Column& col, double threshold, const std::string& suffix, Pred pred) {
    size_t n = col.size();
    auto out = Column::create(DataType::UInt8, n, DeviceType::CPU, col.name() + suffix);
    uint8_t* po = out->data<uint8_t>();
    if (!n) return out;

    auto integers = [&](const auto* values) {
        if (std::isnan(threshold)) {
            std::fill(po, po + n, pred(0.0, threshold) ? 1 : 0);
        } else if (threshold >= 9223372036854775808.0) {
            std::fill(po, po + n, pred(-1, 0) ? 1 : 0);
        } else if (threshold < -9223372036854775808.0) {
            std::fill(po, po + n, pred(1, 0) ? 1 : 0);
        } else {
            const auto integral = static_cast<int64_t>(threshold);
            const int fraction = threshold > static_cast<double>(integral) ? -1 :
                                 threshold < static_cast<double>(integral) ? 1 : 0;
            for (size_t i = 0; i < n; ++i) {
                const int64_t value = values[i];
                const int comparison = value < integral ? -1 : value > integral ? 1 : fraction;
                po[i] = pred(comparison, 0) ? 1 : 0;
            }
        }
    };
    switch (col.type()) {
        case DataType::Float32: {
            const float* pi = col.data<float>();
            float t = static_cast<float>(threshold);
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = pred(pi[i], t) ? 1 : 0;
            break;
        }
        case DataType::Float64: {
            const double* pi = col.data<double>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = pred(pi[i], threshold) ? 1 : 0;
            break;
        }
        case DataType::Int32: integers(col.data<int32_t>()); break;
        case DataType::Int64: integers(col.data<int64_t>()); break;
        case DataType::UInt8:
        case DataType::Bool: integers(col.data<uint8_t>()); break;
        default:
            throw std::runtime_error("Unsupported data type for CPU compare_scalar");
    }
    comparison_validity(*out, col);
    return out;
}

template <typename Pred>
static bool compare_integer_double(int64_t value, double threshold, Pred pred) {
    if (std::isnan(threshold)) return pred(0.0, threshold);
    if (threshold >= 9223372036854775808.0) return pred(-1, 0);
    if (threshold < -9223372036854775808.0) return pred(1, 0);
    const auto integral = static_cast<int64_t>(threshold);
    const int fraction = threshold > static_cast<double>(integral) ? -1 :
                         threshold < static_cast<double>(integral) ? 1 : 0;
    const int comparison = value < integral ? -1 : value > integral ? 1 : fraction;
    return pred(comparison, 0);
}

template <typename Pred>
static std::shared_ptr<Column> compare_binary_impl(const Column& a, const Column& b, const std::string& suffix, Pred pred) {
    if (a.size() != b.size()) throw std::runtime_error("Column size mismatch for comparison");
    size_t n = a.size();
    auto out = Column::create(DataType::UInt8, n, DeviceType::CPU, a.name() + suffix);
    uint8_t* po = out->data<uint8_t>();

    const bool left_text = a.type() == DataType::String || a.type() == DataType::Categorical;
    const bool right_text = b.type() == DataType::String || b.type() == DataType::Categorical;
    if (left_text && right_text) {
        for (size_t i = 0; i < n; ++i) po[i] = pred(a.get_string(i), b.get_string(i)) ? 1 : 0;
    } else if (left_text || right_text) {
        throw std::invalid_argument("Cannot compare text and numeric columns");
    } else if (a.type() == b.type()) {
        switch (a.type()) {
            case DataType::Float32: {
                const float* pa = a.data<float>();
                const float* pb = b.data<float>();
                #pragma clang loop vectorize(enable)
                for (size_t i = 0; i < n; ++i) po[i] = pred(pa[i], pb[i]) ? 1 : 0;
                break;
            }
            case DataType::Float64: {
                const double* pa = a.data<double>();
                const double* pb = b.data<double>();
                #pragma clang loop vectorize(enable)
                for (size_t i = 0; i < n; ++i) po[i] = pred(pa[i], pb[i]) ? 1 : 0;
                break;
            }
            case DataType::Int32: {
                const int32_t* pa = a.data<int32_t>();
                const int32_t* pb = b.data<int32_t>();
                #pragma clang loop vectorize(enable)
                for (size_t i = 0; i < n; ++i) po[i] = pred(pa[i], pb[i]) ? 1 : 0;
                break;
            }
            case DataType::Int64: {
                const int64_t* pa = a.data<int64_t>();
                const int64_t* pb = b.data<int64_t>();
                #pragma clang loop vectorize(enable)
                for (size_t i = 0; i < n; ++i) po[i] = pred(pa[i], pb[i]) ? 1 : 0;
                break;
            }
            case DataType::UInt8:
            case DataType::Bool: {
                const uint8_t* pa = a.data<uint8_t>();
                const uint8_t* pb = b.data<uint8_t>();
                #pragma clang loop vectorize(enable)
                for (size_t i = 0; i < n; ++i) po[i] = pred(pa[i], pb[i]) ? 1 : 0;
                break;
            }
            case DataType::String:
            case DataType::Categorical:
                for (size_t i = 0; i < n; ++i)
                    po[i] = pred(a.get_string(i), b.get_string(i)) ? 1 : 0;
                break;
            default:
                throw std::runtime_error("Unsupported data type for CPU binary comparison");
        }
    } else {
        auto get_val = [](const Column& c, size_t idx) -> double {
            switch (c.type()) {
                case DataType::Float32: return static_cast<double>(c.data<float>()[idx]);
                case DataType::Float64: return c.data<double>()[idx];
                case DataType::Int32:   return static_cast<double>(c.data<int32_t>()[idx]);
                case DataType::Int64:   return static_cast<double>(c.data<int64_t>()[idx]);
                case DataType::UInt8:
                case DataType::Bool:    return static_cast<double>(c.data<uint8_t>()[idx]);
                default: return 0.0;
            }
        };
        const bool left_float = a.type() == DataType::Float32 || a.type() == DataType::Float64;
        const bool right_float = b.type() == DataType::Float32 || b.type() == DataType::Float64;
        auto integer_value = [](const Column& column, size_t row) -> int64_t {
            if (column.type() == DataType::Int64) return column.data<int64_t>()[row];
            if (column.type() == DataType::Int32) return column.data<int32_t>()[row];
            return column.data<uint8_t>()[row];
        };
        for (size_t i = 0; i < n; ++i) {
            if (!left_float && right_float)
                po[i] = compare_integer_double(integer_value(a, i), get_val(b, i), pred);
            else if (left_float && !right_float)
                po[i] = compare_integer_double(integer_value(b, i), get_val(a, i),
                                               [&](auto x, auto y) { return pred(y, x); });
            else if (!left_float && !right_float)
                po[i] = pred(integer_value(a, i), integer_value(b, i));
            else po[i] = pred(get_val(a, i), get_val(b, i));
        }
    }
    comparison_validity(*out, a, &b);
    return out;
}

std::shared_ptr<Column> greater_than(const Column& col, double threshold) {
    return compare_scalar_impl(col, threshold, "_gt", [](auto x, auto y) { return x > y; });
}

std::shared_ptr<Column> greater_than(const Column& a, const Column& b) {
    return compare_binary_impl(a, b, "_gt", [](auto x, auto y) { return x > y; });
}

std::shared_ptr<Column> greater_equal(const Column& col, double threshold) {
    return compare_scalar_impl(col, threshold, "_ge", [](auto x, auto y) { return x >= y; });
}

std::shared_ptr<Column> greater_equal(const Column& a, const Column& b) {
    return compare_binary_impl(a, b, "_ge", [](auto x, auto y) { return x >= y; });
}

std::shared_ptr<Column> less_than(const Column& col, double threshold) {
    return compare_scalar_impl(col, threshold, "_lt", [](auto x, auto y) { return x < y; });
}

std::shared_ptr<Column> less_than(const Column& a, const Column& b) {
    return compare_binary_impl(a, b, "_lt", [](auto x, auto y) { return x < y; });
}

std::shared_ptr<Column> less_equal(const Column& col, double threshold) {
    return compare_scalar_impl(col, threshold, "_le", [](auto x, auto y) { return x <= y; });
}

std::shared_ptr<Column> less_equal(const Column& a, const Column& b) {
    return compare_binary_impl(a, b, "_le", [](auto x, auto y) { return x <= y; });
}

std::shared_ptr<Column> equal(const Column& col, double threshold) {
    return compare_scalar_impl(col, threshold, "_eq", [](auto x, auto y) { return x == y; });
}

std::shared_ptr<Column> equal(const Column& col, const std::string& value) {
    if (col.type() != DataType::String && col.type() != DataType::Categorical)
        throw std::runtime_error("String equality requires a string or categorical column");
    auto out = Column::create(DataType::UInt8, col.size(), DeviceType::CPU, col.name() + "_eq");
    uint8_t* result = out->data<uint8_t>();
    for (size_t i = 0; i < col.size(); ++i) result[i] = col.get_string(i) == value;
    comparison_validity(*out, col);
    return out;
}

std::shared_ptr<Column> equal(const Column& a, const Column& b) {
    return compare_binary_impl(a, b, "_eq", [](auto x, auto y) { return x == y; });
}

std::shared_ptr<Column> not_equal(const Column& col, double threshold) {
    return compare_scalar_impl(col, threshold, "_ne", [](auto x, auto y) { return x != y; });
}

std::shared_ptr<Column> not_equal(const Column& col, const std::string& value) {
    if (col.type() != DataType::String && col.type() != DataType::Categorical)
        throw std::runtime_error("String inequality requires a string or categorical column");
    auto out = Column::create(DataType::UInt8, col.size(), DeviceType::CPU, col.name() + "_ne");
    uint8_t* result = out->data<uint8_t>();
    for (size_t i = 0; i < col.size(); ++i) result[i] = col.get_string(i) != value;
    comparison_validity(*out, col);
    return out;
}

std::shared_ptr<Column> not_equal(const Column& a, const Column& b) {
    return compare_binary_impl(a, b, "_ne", [](auto x, auto y) { return x != y; });
}

// ==============================================================================
// Boolean & Bitwise (&, |, ~, ^)
// ==============================================================================

template <typename Op>
static std::shared_ptr<Column> bitwise_binary_impl(const Column& a, const Column& b, const std::string& suffix, Op op) {
    if (a.size() != b.size()) throw std::runtime_error("Column size mismatch for bitwise operation");
    const auto boolean = [](DataType type) { return type == DataType::Bool || type == DataType::UInt8; };
    if (a.type() != b.type() && !(boolean(a.type()) && boolean(b.type())))
        throw std::invalid_argument("Bitwise operands must have matching types");
    size_t n = a.size();
    auto out = Column::create(a.type(), n, DeviceType::CPU, a.name() + suffix);

    switch (a.type()) {
        case DataType::UInt8:
        case DataType::Bool: {
            const uint8_t* pa = a.data<uint8_t>();
            const uint8_t* pb = b.data<uint8_t>();
            uint8_t* po = out->data<uint8_t>();
            size_t n64 = n / 8;
            const uint64_t* pa64 = reinterpret_cast<const uint64_t*>(pa);
            const uint64_t* pb64 = reinterpret_cast<const uint64_t*>(pb);
            uint64_t* po64 = reinterpret_cast<uint64_t*>(po);
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n64; ++i) {
                po64[i] = op(pa64[i], pb64[i]);
            }
            for (size_t i = n64 * 8; i < n; ++i) {
                po[i] = static_cast<uint8_t>(op(pa[i], pb[i]));
            }
            break;
        }
        case DataType::Int32: {
            const int32_t* pa = a.data<int32_t>();
            const int32_t* pb = b.data<int32_t>();
            int32_t* po = out->data<int32_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = op(pa[i], pb[i]);
            break;
        }
        case DataType::Int64: {
            const int64_t* pa = a.data<int64_t>();
            const int64_t* pb = b.data<int64_t>();
            int64_t* po = out->data<int64_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = op(pa[i], pb[i]);
            break;
        }
        default:
            throw std::runtime_error("Bitwise operations only supported on integer, UInt8, or boolean columns");
    }
    if (a.has_nulls() || b.has_nulls()) {
        auto bitmap = nulls::create_null_bitmap(n, true, DeviceType::CPU);
        const bool boolean = a.type() == DataType::UInt8 || a.type() == DataType::Bool;
        const bool is_and = op(0, 1) == 0 && op(1, 1) == 1;
        const bool is_or = op(0, 1) == 1 && op(1, 1) == 1;
        for (size_t i = 0; i < n; ++i) {
            const bool av = !nulls::is_null(a, i), bv = !nulls::is_null(b, i);
            bool valid = av && bv;
            if (boolean && !valid) {
                const auto left = a.data<uint8_t>()[i], right = b.data<uint8_t>()[i];
                if (is_and && ((av && left == 0) || (bv && right == 0))) {
                    valid = true; out->data<uint8_t>()[i] = 0;
                } else if (is_or && ((av && left == 1) || (bv && right == 1))) {
                    valid = true; out->data<uint8_t>()[i] = 1;
                }
            }
            nulls::set_null_bit(bitmap->as<uint8_t>(), i, valid);
        }
        out->set_null_bitmap(std::move(bitmap));
    }
    return out;
}

std::shared_ptr<Column> bitwise_and(const Column& a, const Column& b) {
    return bitwise_binary_impl(a, b, "_and", [](auto x, auto y) { return x & y; });
}

std::shared_ptr<Column> bitwise_or(const Column& a, const Column& b) {
    return bitwise_binary_impl(a, b, "_or", [](auto x, auto y) { return x | y; });
}

std::shared_ptr<Column> bitwise_xor(const Column& a, const Column& b) {
    return bitwise_binary_impl(a, b, "_xor", [](auto x, auto y) { return x ^ y; });
}

std::shared_ptr<Column> bitwise_not(const Column& a) {
    size_t n = a.size();
    auto out = Column::create(a.type(), n, DeviceType::CPU, a.name() + "_not");

    switch (a.type()) {
        case DataType::UInt8:
        case DataType::Bool: {
            const uint8_t* pa = a.data<uint8_t>();
            uint8_t* po = out->data<uint8_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = (pa[i] == 0) ? 1 : 0;
            break;
        }
        case DataType::Int32: {
            const int32_t* pa = a.data<int32_t>();
            int32_t* po = out->data<int32_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = ~pa[i];
            break;
        }
        case DataType::Int64: {
            const int64_t* pa = a.data<int64_t>();
            int64_t* po = out->data<int64_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = ~pa[i];
            break;
        }
        default:
            throw std::runtime_error("Bitwise NOT only supported on integer, UInt8, or boolean columns");
    }
    if (a.has_nulls()) out->set_null_bitmap(a.null_bitmap());
    return out;
}

// ==============================================================================
// Filtering
// ==============================================================================

namespace {

// Branchless extraction of nonzero mask positions in [begin, end) into out.
// Writes stop once `expected` matches are stored, so the unconditional store
// never touches a slot that belongs to another chunk.
inline void extract_range(const uint8_t* pmask, size_t begin, size_t end, size_t expected, uint32_t* out) {
    size_t k = 0;
    for (size_t i = begin; i < end && k < expected; ++i) {
        out[k] = static_cast<uint32_t>(i);
        k += (pmask[i] != 0);
    }
}

inline size_t count_range(const uint8_t* pmask, size_t begin, size_t end) {
    size_t count = 0;
    for (size_t i = begin; i < end; ++i) count += (pmask[i] != 0);
    return count;
}

}  // namespace

std::vector<uint32_t> extract_matching_indices(const Column& mask) {
    const size_t n = mask.size();
    if (n == 0) return {};
    if (mask.type() != DataType::Bool && mask.type() != DataType::UInt8)
        throw std::invalid_argument("Filter mask must be a boolean or UInt8 column");
    const uint8_t* pmask = mask.data<uint8_t>();
    if (mask.has_nulls()) {
        std::vector<uint32_t> indices;
        for (size_t i = 0; i < n; ++i)
            if (pmask[i] && !nulls::is_null(mask, i)) indices.push_back(static_cast<uint32_t>(i));
        return indices;
    }

    // Chunks are processed in parallel for large masks; output order is row order.
    size_t chunks = 1;
    if (n >= (1u << 20)) {
        const size_t hw = std::max<size_t>(1, std::thread::hardware_concurrency());
        chunks = std::min<size_t>(hw, 16);
    }
    const size_t step = (n + chunks - 1) / chunks;
    std::vector<size_t> counts(chunks, 0);
    auto for_each_chunk = [&](auto&& body) {
        if (chunks == 1) { body(0); return; }
        std::vector<std::future<void>> tasks;
        tasks.reserve(chunks);
        for (size_t c = 0; c < chunks; ++c) tasks.push_back(std::async(std::launch::async, body, c));
        for (auto& t : tasks) t.get();
    };

    for_each_chunk([&](size_t c) {
        const size_t b = std::min(n, c * step), e = std::min(n, b + step);
        counts[c] = count_range(pmask, b, e);
    });
    std::vector<size_t> offsets(chunks + 1, 0);
    for (size_t c = 0; c < chunks; ++c) offsets[c + 1] = offsets[c] + counts[c];

    std::vector<uint32_t> indices(offsets[chunks]);
    for_each_chunk([&](size_t c) {
        const size_t b = std::min(n, c * step), e = std::min(n, b + step);
        if (counts[c]) extract_range(pmask, b, e, counts[c], indices.data() + offsets[c]);
    });
    return indices;
}

template<typename T>
static inline void gather_elements(const T* src, const uint32_t* indices, size_t count, T* dst) {
    size_t i = 0;
    size_t count4 = count >= 4 ? count - 3 : 0;
    for (; i < count4; i += 4) {
        T v0 = src[indices[i]];
        T v1 = src[indices[i + 1]];
        T v2 = src[indices[i + 2]];
        T v3 = src[indices[i + 3]];
        dst[i] = v0;
        dst[i + 1] = v1;
        dst[i + 2] = v2;
        dst[i + 3] = v3;
    }
    for (; i < count; ++i) {
        dst[i] = src[indices[i]];
    }
}

std::shared_ptr<Column> filter_indices(const Column& col, const uint32_t* indices, size_t count) {
    // Preserve the optimized common numeric path, and delegate bitmap or
    // metadata-sensitive gathers to the shared implementation.
    const DataType type = col.type();
    if (col.has_nulls() || !(type == DataType::Float32 || type == DataType::Float64
            || type == DataType::Int32 || type == DataType::Int64 || type == DataType::Timestamp
            || type == DataType::UInt8 || type == DataType::Bool || type == DataType::String)) {
        if (count && !indices) throw std::invalid_argument("filter_indices requires indices");
        std::vector<uint64_t> wide(count);
        for (size_t i = 0; i < count; ++i) wide[i] = indices[i];
        return relational::take(col, wide.data(), count);
    }
    auto out = Column::create(col.type(), count, DeviceType::CPU, col.name());

    switch (col.type()) {
        case DataType::Float32:
            gather_elements(col.data<float>(), indices, count, out->data<float>());
            break;
        case DataType::Float64:
            gather_elements(col.data<double>(), indices, count, out->data<double>());
            break;
        case DataType::Int32:
            gather_elements(col.data<int32_t>(), indices, count, out->data<int32_t>());
            break;
        case DataType::Int64:
        case DataType::Timestamp:
            gather_elements(col.data<int64_t>(), indices, count, out->data<int64_t>());
            break;
        case DataType::UInt8:
        case DataType::Bool:
            gather_elements(col.data<uint8_t>(), indices, count, out->data<uint8_t>());
            break;
        case DataType::String: {
            std::vector<std::string> filtered;
            filtered.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                filtered.emplace_back(col.get_string(indices[i]));
            }
            return Column::from_strings(filtered, col.device(), col.name());
        }
        case DataType::Categorical: {
            std::vector<std::string> filtered;
            filtered.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                filtered.emplace_back(col.get_string(indices[i]));
            }
            return Column::from_categorical(filtered, col.device(), col.name());
        }
        case DataType::Decimal128:
            out->set_decimal_metadata(col.decimal_precision(), col.decimal_scale());
            gather_elements(col.data<__int128_t>(), indices, count, out->data<__int128_t>());
            break;
        default:
            throw std::runtime_error("Unsupported data type for CPU filter");
    }

    return out;
}

std::shared_ptr<Column> filter(const Column& col, const Column& mask) {
    if (col.size() != mask.size()) {
        throw std::runtime_error("Column and mask length mismatch in filter");
    }

    auto indices = extract_matching_indices(mask);
    return filter_indices(col, indices.data(), indices.size());
}

} // namespace cpu
} // namespace openkl
