#include "cpu_engine.hpp"
#include <cmath>
#include <limits>
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace openkl {
namespace cpu {

// ==============================================================================
// Reductions & Statistics
// ==============================================================================

double sum(const Column& col) {
    size_t n = col.size();
    if (n == 0) return 0.0;

    switch (col.type()) {
        case DataType::Float32: {
            const float* p = col.data<float>();
            float total = 0.0f;
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) total += p[i];
            return static_cast<double>(total);
        }
        case DataType::Float64: {
            const double* p = col.data<double>();
            double total = 0.0;
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) total += p[i];
            return total;
        }
        case DataType::Int32: {
            const int32_t* p = col.data<int32_t>();
            int64_t total = 0;
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) total += p[i];
            return static_cast<double>(total);
        }
        case DataType::Int64: {
            const int64_t* p = col.data<int64_t>();
            int64_t total = 0;
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) total += p[i];
            return static_cast<double>(total);
        }
        case DataType::UInt8:
        case DataType::Bool: {
            const uint8_t* p = col.data<uint8_t>();
            uint64_t total = 0;
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) total += p[i];
            return static_cast<double>(total);
        }
        default:
            throw std::runtime_error("Unsupported data type for CPU sum");
    }
}

double mean(const Column& col) {
    if (col.size() == 0) return 0.0;
    return sum(col) / static_cast<double>(col.size());
}

double min(const Column& col) {
    size_t n = col.size();
    if (n == 0) return std::numeric_limits<double>::quiet_NaN();

    switch (col.type()) {
        case DataType::Float32: {
            const float* p = col.data<float>();
            float val = p[0];
            for (size_t i = 1; i < n; ++i) if (p[i] < val) val = p[i];
            return static_cast<double>(val);
        }
        case DataType::Float64: {
            const double* p = col.data<double>();
            double val = p[0];
            for (size_t i = 1; i < n; ++i) if (p[i] < val) val = p[i];
            return val;
        }
        case DataType::Int32: {
            const int32_t* p = col.data<int32_t>();
            int32_t val = p[0];
            for (size_t i = 1; i < n; ++i) if (p[i] < val) val = p[i];
            return static_cast<double>(val);
        }
        case DataType::Int64: {
            const int64_t* p = col.data<int64_t>();
            int64_t val = p[0];
            for (size_t i = 1; i < n; ++i) if (p[i] < val) val = p[i];
            return static_cast<double>(val);
        }
        case DataType::UInt8:
        case DataType::Bool: {
            const uint8_t* p = col.data<uint8_t>();
            uint8_t val = p[0];
            for (size_t i = 1; i < n; ++i) if (p[i] < val) val = p[i];
            return static_cast<double>(val);
        }
        default:
            throw std::runtime_error("Unsupported data type for CPU min");
    }
}

double max(const Column& col) {
    size_t n = col.size();
    if (n == 0) return std::numeric_limits<double>::quiet_NaN();

    switch (col.type()) {
        case DataType::Float32: {
            const float* p = col.data<float>();
            float val = p[0];
            for (size_t i = 1; i < n; ++i) if (p[i] > val) val = p[i];
            return static_cast<double>(val);
        }
        case DataType::Float64: {
            const double* p = col.data<double>();
            double val = p[0];
            for (size_t i = 1; i < n; ++i) if (p[i] > val) val = p[i];
            return val;
        }
        case DataType::Int32: {
            const int32_t* p = col.data<int32_t>();
            int32_t val = p[0];
            for (size_t i = 1; i < n; ++i) if (p[i] > val) val = p[i];
            return static_cast<double>(val);
        }
        case DataType::Int64: {
            const int64_t* p = col.data<int64_t>();
            int64_t val = p[0];
            for (size_t i = 1; i < n; ++i) if (p[i] > val) val = p[i];
            return static_cast<double>(val);
        }
        case DataType::UInt8:
        case DataType::Bool: {
            const uint8_t* p = col.data<uint8_t>();
            uint8_t val = p[0];
            for (size_t i = 1; i < n; ++i) if (p[i] > val) val = p[i];
            return static_cast<double>(val);
        }
        default:
            throw std::runtime_error("Unsupported data type for CPU max");
    }
}

double var(const Column& col, size_t ddof) {
    size_t n = col.size();
    if (n <= ddof) return std::numeric_limits<double>::quiet_NaN();

    double avg = mean(col);
    double sum_sq = 0.0;

    switch (col.type()) {
        case DataType::Float32: {
            const float* p = col.data<float>();
            float a = static_cast<float>(avg);
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) {
                float diff = p[i] - a;
                sum_sq += static_cast<double>(diff * diff);
            }
            break;
        }
        case DataType::Float64: {
            const double* p = col.data<double>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) {
                double diff = p[i] - avg;
                sum_sq += diff * diff;
            }
            break;
        }
        case DataType::Int32: {
            const int32_t* p = col.data<int32_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) {
                double diff = static_cast<double>(p[i]) - avg;
                sum_sq += diff * diff;
            }
            break;
        }
        case DataType::Int64: {
            const int64_t* p = col.data<int64_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) {
                double diff = static_cast<double>(p[i]) - avg;
                sum_sq += diff * diff;
            }
            break;
        }
        case DataType::UInt8:
        case DataType::Bool: {
            const uint8_t* p = col.data<uint8_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) {
                double diff = static_cast<double>(p[i]) - avg;
                sum_sq += diff * diff;
            }
            break;
        }
        default:
            throw std::runtime_error("Unsupported data type for CPU var");
    }

    return sum_sq / static_cast<double>(n - ddof);
}

double std(const Column& col, size_t ddof) {
    double v = var(col, ddof);
    if (std::isnan(v) || v < 0.0) return std::numeric_limits<double>::quiet_NaN();
    return std::sqrt(v);
}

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
    return out;
}

std::shared_ptr<Column> modulo(const Column& a, const Column& b) {
    if (a.size() != b.size()) throw std::runtime_error("Column size mismatch for modulo");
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
                po[i] = (y == 0.0f) ? std::numeric_limits<float>::quiet_NaN() : (pa[i] - std::floor(pa[i] / y) * y);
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
                po[i] = (y == 0.0) ? std::numeric_limits<double>::quiet_NaN() : (pa[i] - std::floor(pa[i] / y) * y);
            }
            break;
        }
        case DataType::Int32: {
            const int32_t* pa = a.data<int32_t>();
            const int32_t* pb = b.data<int32_t>();
            int32_t* po = out->data<int32_t>();
            for (size_t i = 0; i < n; ++i) {
                int32_t y = pb[i];
                if (y == 0) po[i] = 0;
                else po[i] = ((pa[i] % y) + y) % y;
            }
            break;
        }
        case DataType::Int64: {
            const int64_t* pa = a.data<int64_t>();
            const int64_t* pb = b.data<int64_t>();
            int64_t* po = out->data<int64_t>();
            for (size_t i = 0; i < n; ++i) {
                int64_t y = pb[i];
                if (y == 0) po[i] = 0;
                else po[i] = ((pa[i] % y) + y) % y;
            }
            break;
        }
        default:
            throw std::runtime_error("Unsupported data type for CPU modulo");
    }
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
    return out;
}

std::shared_ptr<Column> modulo_scalar(const Column& col, double scalar) {
    size_t n = col.size();
    auto out = Column::create(col.type(), n, DeviceType::CPU, col.name());

    switch (col.type()) {
        case DataType::Float32: {
            const float* pi = col.data<float>();
            float* po = out->data<float>();
            float s = static_cast<float>(scalar);
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) {
                po[i] = (s == 0.0f) ? std::numeric_limits<float>::quiet_NaN() : (pi[i] - std::floor(pi[i] / s) * s);
            }
            break;
        }
        case DataType::Float64: {
            const double* pi = col.data<double>();
            double* po = out->data<double>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) {
                po[i] = (scalar == 0.0) ? std::numeric_limits<double>::quiet_NaN() : (pi[i] - std::floor(pi[i] / scalar) * scalar);
            }
            break;
        }
        case DataType::Int32: {
            const int32_t* pi = col.data<int32_t>();
            int32_t* po = out->data<int32_t>();
            int32_t s = static_cast<int32_t>(scalar);
            for (size_t i = 0; i < n; ++i) {
                if (s == 0) po[i] = 0;
                else po[i] = ((pi[i] % s) + s) % s;
            }
            break;
        }
        case DataType::Int64: {
            const int64_t* pi = col.data<int64_t>();
            int64_t* po = out->data<int64_t>();
            int64_t s = static_cast<int64_t>(scalar);
            for (size_t i = 0; i < n; ++i) {
                if (s == 0) po[i] = 0;
                else po[i] = ((pi[i] % s) + s) % s;
            }
            break;
        }
        default:
            throw std::runtime_error("Unsupported data type for CPU modulo_scalar");
    }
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
    return out;
}

// ==============================================================================
// Comparisons (Scalar & Binary)
// ==============================================================================

template <typename Pred>
static std::shared_ptr<Column> compare_scalar_impl(const Column& col, double threshold, const std::string& suffix, Pred pred) {
    size_t n = col.size();
    auto out = Column::create(DataType::UInt8, n, DeviceType::CPU, col.name() + suffix);
    uint8_t* po = out->data<uint8_t>();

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
        case DataType::Int32: {
            const int32_t* pi = col.data<int32_t>();
            int32_t t = static_cast<int32_t>(threshold);
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = pred(pi[i], t) ? 1 : 0;
            break;
        }
        case DataType::Int64: {
            const int64_t* pi = col.data<int64_t>();
            int64_t t = static_cast<int64_t>(threshold);
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = pred(pi[i], t) ? 1 : 0;
            break;
        }
        case DataType::UInt8:
        case DataType::Bool: {
            const uint8_t* pi = col.data<uint8_t>();
            uint8_t t = static_cast<uint8_t>(threshold);
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = pred(pi[i], t) ? 1 : 0;
            break;
        }
        default:
            throw std::runtime_error("Unsupported data type for CPU compare_scalar");
    }
    return out;
}

template <typename Pred>
static std::shared_ptr<Column> compare_binary_impl(const Column& a, const Column& b, const std::string& suffix, Pred pred) {
    if (a.size() != b.size()) throw std::runtime_error("Column size mismatch for comparison");
    size_t n = a.size();
    auto out = Column::create(DataType::UInt8, n, DeviceType::CPU, a.name() + suffix);
    uint8_t* po = out->data<uint8_t>();

    if (a.type() == b.type()) {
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
        for (size_t i = 0; i < n; ++i) po[i] = pred(get_val(a, i), get_val(b, i)) ? 1 : 0;
    }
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

std::shared_ptr<Column> equal(const Column& a, const Column& b) {
    return compare_binary_impl(a, b, "_eq", [](auto x, auto y) { return x == y; });
}

std::shared_ptr<Column> not_equal(const Column& col, double threshold) {
    return compare_scalar_impl(col, threshold, "_ne", [](auto x, auto y) { return x != y; });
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
    return out;
}

// ==============================================================================
// Filtering
// ==============================================================================

std::vector<uint32_t> extract_matching_indices(const Column& mask) {
    size_t n = mask.size();
    if (n == 0) return {};
    const uint8_t* pmask = mask.data<uint8_t>();

    // Pass 1: Quick 64-bit word count skipping all-zero chunks
    size_t n64 = n / 8;
    const uint64_t* p64 = reinterpret_cast<const uint64_t*>(pmask);
    size_t match_count = 0;

    for (size_t i = 0; i < n64; ++i) {
        uint64_t w = p64[i];
        if (w != 0) {
            const uint8_t* b = reinterpret_cast<const uint8_t*>(&w);
            match_count += (b[0] != 0) + (b[1] != 0) + (b[2] != 0) + (b[3] != 0) +
                           (b[4] != 0) + (b[5] != 0) + (b[6] != 0) + (b[7] != 0);
        }
    }
    for (size_t i = n64 * 8; i < n; ++i) {
        if (pmask[i]) match_count++;
    }

    // Pass 2: Extract matching row indices
    std::vector<uint32_t> indices(match_count);
    uint32_t* out = indices.data();
    size_t k = 0;

    for (size_t i = 0; i < n64; ++i) {
        uint64_t w = p64[i];
        if (w != 0) {
            uint32_t base = static_cast<uint32_t>(i * 8);
            const uint8_t* b = reinterpret_cast<const uint8_t*>(&w);
            if (b[0]) out[k++] = base;
            if (b[1]) out[k++] = base + 1;
            if (b[2]) out[k++] = base + 2;
            if (b[3]) out[k++] = base + 3;
            if (b[4]) out[k++] = base + 4;
            if (b[5]) out[k++] = base + 5;
            if (b[6]) out[k++] = base + 6;
            if (b[7]) out[k++] = base + 7;
        }
    }
    for (size_t i = n64 * 8; i < n; ++i) {
        if (pmask[i]) out[k++] = static_cast<uint32_t>(i);
    }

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
