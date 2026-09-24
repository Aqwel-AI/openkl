#include "cpu_engine.hpp"
#include <stdexcept>
#include <vector>

namespace openkl {
namespace cpu {

double sum(const Column& col) {
    size_t n = col.size();
    if (n == 0) return 0.0;

    switch (col.type()) {
        case DataType::Float32: {
            const float* p = col.data<float>();
            float total = 0.0f;
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) {
                total += p[i];
            }
            return static_cast<double>(total);
        }
        case DataType::Float64: {
            const double* p = col.data<double>();
            double total = 0.0;
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) {
                total += p[i];
            }
            return total;
        }
        case DataType::Int32: {
            const int32_t* p = col.data<int32_t>();
            int64_t total = 0;
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) {
                total += p[i];
            }
            return static_cast<double>(total);
        }
        case DataType::Int64: {
            const int64_t* p = col.data<int64_t>();
            int64_t total = 0;
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) {
                total += p[i];
            }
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

std::shared_ptr<Column> add(const Column& a, const Column& b) {
    if (a.size() != b.size()) {
        throw std::runtime_error("Column size mismatch for add");
    }
    if (a.type() != b.type()) {
        throw std::runtime_error("Column type mismatch for add");
    }

    size_t n = a.size();
    auto out = Column::create(a.type(), n, DeviceType::CPU, a.name());

    switch (a.type()) {
        case DataType::Float32: {
            const float* pa = a.data<float>();
            const float* pb = b.data<float>();
            float* po = out->data<float>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = pa[i] + pb[i];
            break;
        }
        case DataType::Float64: {
            const double* pa = a.data<double>();
            const double* pb = b.data<double>();
            double* po = out->data<double>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = pa[i] + pb[i];
            break;
        }
        case DataType::Int32: {
            const int32_t* pa = a.data<int32_t>();
            const int32_t* pb = b.data<int32_t>();
            int32_t* po = out->data<int32_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = pa[i] + pb[i];
            break;
        }
        case DataType::Int64: {
            const int64_t* pa = a.data<int64_t>();
            const int64_t* pb = b.data<int64_t>();
            int64_t* po = out->data<int64_t>();
            #pragma clang loop vectorize(enable)
            for (size_t i = 0; i < n; ++i) po[i] = pa[i] + pb[i];
            break;
        }
        default:
            throw std::runtime_error("Unsupported data type for CPU add");
    }

    return out;
}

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

std::shared_ptr<Column> greater_than(const Column& col, double threshold) {
    size_t n = col.size();
    auto out = Column::create(DataType::UInt8, n, DeviceType::CPU, col.name() + "_gt");
    uint8_t* po = out->data<uint8_t>();

    switch (col.type()) {
        case DataType::Float32: {
            const float* pi = col.data<float>();
            float t = static_cast<float>(threshold);
            for (size_t i = 0; i < n; ++i) po[i] = (pi[i] > t) ? 1 : 0;
            break;
        }
        case DataType::Float64: {
            const double* pi = col.data<double>();
            for (size_t i = 0; i < n; ++i) po[i] = (pi[i] > threshold) ? 1 : 0;
            break;
        }
        case DataType::Int32: {
            const int32_t* pi = col.data<int32_t>();
            int32_t t = static_cast<int32_t>(threshold);
            for (size_t i = 0; i < n; ++i) po[i] = (pi[i] > t) ? 1 : 0;
            break;
        }
        case DataType::Int64: {
            const int64_t* pi = col.data<int64_t>();
            int64_t t = static_cast<int64_t>(threshold);
            for (size_t i = 0; i < n; ++i) po[i] = (pi[i] > t) ? 1 : 0;
            break;
        }
        default:
            throw std::runtime_error("Unsupported data type for CPU greater_than");
    }

    return out;
}

std::shared_ptr<Column> filter(const Column& col, const Column& mask) {
    if (col.size() != mask.size()) {
        throw std::runtime_error("Column and mask length mismatch in filter");
    }

    size_t n = col.size();
    const uint8_t* pmask = mask.data<uint8_t>();

    // Count matching rows
    size_t match_count = 0;
    for (size_t i = 0; i < n; ++i) {
        if (pmask[i]) match_count++;
    }

    auto out = Column::create(col.type(), match_count, DeviceType::CPU, col.name());

    switch (col.type()) {
        case DataType::Float32: {
            const float* pi = col.data<float>();
            float* po = out->data<float>();
            size_t idx = 0;
            for (size_t i = 0; i < n; ++i) {
                if (pmask[i]) po[idx++] = pi[i];
            }
            break;
        }
        case DataType::Float64: {
            const double* pi = col.data<double>();
            double* po = out->data<double>();
            size_t idx = 0;
            for (size_t i = 0; i < n; ++i) {
                if (pmask[i]) po[idx++] = pi[i];
            }
            break;
        }
        case DataType::Int32: {
            const int32_t* pi = col.data<int32_t>();
            int32_t* po = out->data<int32_t>();
            size_t idx = 0;
            for (size_t i = 0; i < n; ++i) {
                if (pmask[i]) po[idx++] = pi[i];
            }
            break;
        }
        case DataType::Int64: {
            const int64_t* pi = col.data<int64_t>();
            int64_t* po = out->data<int64_t>();
            size_t idx = 0;
            for (size_t i = 0; i < n; ++i) {
                if (pmask[i]) po[idx++] = pi[i];
            }
            break;
        }
        default:
            throw std::runtime_error("Unsupported data type for CPU filter");
    }

    return out;
}

} // namespace cpu
} // namespace openkl
