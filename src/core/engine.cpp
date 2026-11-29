#include "openkl/compute/engine.hpp"
#include "cpu_engine.hpp"
#include <iostream>
#include <cmath>
#include <limits>

#ifdef OPENKL_ENABLE_METAL
#include "../metal/metal_engine.h"
#endif

#ifdef OPENKL_ENABLE_CUDA
#include "../cuda/cuda_engine.h"
#endif
#ifdef OPENKL_ENABLE_HIP
#include "../hip/hip_engine.h"
#endif

namespace openkl {

bool Engine::is_metal_available() {
#ifdef OPENKL_ENABLE_METAL
    return metal::is_available();
#else
    return false;
#endif
}

bool Engine::is_cuda_available() {
#ifdef OPENKL_ENABLE_CUDA
    return cuda::is_available();
#else
    return false;
#endif
}

bool Engine::is_hip_available() {
#ifdef OPENKL_ENABLE_HIP
    return hip::is_available();
#else
    return false;
#endif
}

std::string Engine::get_device_info() {
    std::string info = "OpenKL Backend: ";
#ifdef OPENKL_ENABLE_METAL
    if (metal::is_available()) {
        info += "Metal (" + metal::get_device_name() + ") + ";
    }
#endif
#ifdef OPENKL_ENABLE_CUDA
    if (cuda::is_available()) {
        info += "CUDA (" + cuda::get_device_name() + ") + ";
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (hip::is_available()) {
        info += "HIP (" + hip::get_device_name() + ") + ";
    }
#endif
    info += "CPU SIMD";
    return info;
}

DeviceType Engine::resolve_device(DeviceType req, const Column& col) {
    if (req == DeviceType::Auto) {
        if (col.device() == DeviceType::Metal && is_metal_available()) {
            return DeviceType::Metal;
        }
        if (col.device() == DeviceType::CUDA && is_cuda_available()) {
            return DeviceType::CUDA;
        }
        if (col.device() == DeviceType::HIP && is_hip_available()) return DeviceType::HIP;
        if (is_metal_available() && col.size() >= 1024 &&
            (col.type() == DataType::Float32 || col.type() == DataType::Int32 || col.type() == DataType::UInt8)) {
            return DeviceType::Metal;
        }
        if (is_cuda_available() && col.size() >= 1024 &&
            (col.type() == DataType::Float32 || col.type() == DataType::Int32 || col.type() == DataType::UInt8)) {
            return DeviceType::CUDA;
        }
        if (is_hip_available() && col.size() >= 1024 && col.type() == DataType::Float32) return DeviceType::HIP;
        return DeviceType::CPU;
    }
    return req;
}

// ==============================================================================
// Reductions & Statistics
// ==============================================================================

double Engine::sum(const Column& col, DeviceType device) {
    if (col.has_nulls()) return cpu::sum(col);
    if (col.size() == 0) return 0.0;
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available()) {
        void* handle = col.buffer() ? col.buffer()->native_handle() : nullptr;
        switch (col.type()) {
            case DataType::Float32:
                return metal::sum_float(col.data<float>(), col.size(), handle);
            case DataType::Int32:
                return metal::sum_int32(col.data<int32_t>(), col.size(), handle);
            case DataType::Float64:
                return metal::sum_double(col.data<double>(), col.size(), handle);
            case DataType::Int64:
                return metal::sum_int64(col.data<int64_t>(), col.size(), handle);
            default:
                break;
        }
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available()) {
        switch (col.type()) {
            case DataType::Float32:
                return cuda::sum_float(col.data<float>(), col.size());
            case DataType::Int32:
                return cuda::sum_int32(col.data<int32_t>(), col.size());
            case DataType::Float64:
                return cuda::sum_double(col.data<double>(), col.size());
            case DataType::Int64:
                return cuda::sum_int64(col.data<int64_t>(), col.size());
            default:
                break;
        }
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available()) {
        switch (col.type()) {
            case DataType::Float32:
                return hip::sum_float(col.data<float>(), col.size());
            case DataType::Int32:
                return hip::sum_int32(col.data<int32_t>(), col.size());
            case DataType::Float64:
                return hip::sum_double(col.data<double>(), col.size());
            case DataType::Int64:
                return hip::sum_int64(col.data<int64_t>(), col.size());
            default:
                break;
        }
    }
#endif

    return cpu::sum(col);
}

double Engine::mean(const Column& col, DeviceType device) {
    if (col.has_nulls()) return cpu::mean(col);
    if (col.size() == 0) return 0.0;
    return sum(col, device) / static_cast<double>(col.size());
}

double Engine::min(const Column& col, DeviceType device) {
    if (col.has_nulls()) return cpu::min(col);
    if (col.size() == 0) return std::numeric_limits<double>::quiet_NaN();
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available()) {
        void* handle = col.buffer() ? col.buffer()->native_handle() : nullptr;
        if (col.type() == DataType::Float32) {
            return metal::min_float(col.data<float>(), col.size(), handle);
        }
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() && col.type() == DataType::Float32) {
        return cuda::min_float(col.data<float>(), col.size());
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() && col.type() == DataType::Float32) {
        return hip::min_float(col.data<float>(), col.size());
    }
#endif

    return cpu::min(col);
}

double Engine::max(const Column& col, DeviceType device) {
    if (col.has_nulls()) return cpu::max(col);
    if (col.size() == 0) return std::numeric_limits<double>::quiet_NaN();
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available()) {
        void* handle = col.buffer() ? col.buffer()->native_handle() : nullptr;
        if (col.type() == DataType::Float32) {
            return metal::max_float(col.data<float>(), col.size(), handle);
        }
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() && col.type() == DataType::Float32) {
        return cuda::max_float(col.data<float>(), col.size());
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() && col.type() == DataType::Float32) {
        return hip::max_float(col.data<float>(), col.size());
    }
#endif

    return cpu::max(col);
}

double Engine::var(const Column& col, size_t ddof, DeviceType device) {
    if (col.has_nulls()) return cpu::var(col, ddof);
    size_t n = col.size();
    if (n <= ddof) return std::numeric_limits<double>::quiet_NaN();
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() && col.type() == DataType::Float32) {
        double avg = mean(col, DeviceType::Metal);
        auto diff = subtract_scalar(col, avg, DeviceType::Metal);
        auto sq_diff = multiply(*diff, *diff, DeviceType::Metal);
        double sum_sq = sum(*sq_diff, DeviceType::Metal);
        return sum_sq / static_cast<double>(n - ddof);
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() && col.type() == DataType::Float32) {
        double avg = mean(col, DeviceType::CUDA);
        auto diff = subtract_scalar(col, avg, DeviceType::CUDA);
        auto sq_diff = multiply(*diff, *diff, DeviceType::CUDA);
        double sum_sq = sum(*sq_diff, DeviceType::CUDA);
        return sum_sq / static_cast<double>(n - ddof);
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() && col.type() == DataType::Float32) {
        double avg = mean(col, DeviceType::HIP);
        auto diff = subtract_scalar(col, avg, DeviceType::HIP);
        auto sq_diff = multiply(*diff, *diff, DeviceType::HIP);
        double sum_sq = sum(*sq_diff, DeviceType::HIP);
        return sum_sq / static_cast<double>(n - ddof);
    }
#endif

    (void)target;
    return cpu::var(col, ddof);
}

double Engine::std(const Column& col, size_t ddof, DeviceType device) {
    if (col.has_nulls()) return cpu::std(col, ddof);
    double v = var(col, ddof, device);
    if (std::isnan(v) || v < 0.0) return std::numeric_limits<double>::quiet_NaN();
    return std::sqrt(v);
}

// ==============================================================================
// Unary Math Functions
// ==============================================================================

std::shared_ptr<Column> Engine::abs(const Column& col, DeviceType device) {
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::Metal, col.name() + "_abs");
        void* h_in = col.buffer() ? col.buffer()->native_handle() : nullptr;
        void* h_out = out->buffer() ? out->buffer()->native_handle() : nullptr;
        metal::abs_float(col.data<float>(), out->data<float>(), col.size(), h_in, h_out);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::CUDA, col.name() + "_abs");
        cuda::abs_float(col.data<float>(), out->data<float>(), col.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::HIP, col.name() + "_abs");
        hip::abs_float(col.data<float>(), out->data<float>(), col.size());
        return out;
    }
#endif

    (void)target;
    return cpu::abs(col);
}

std::shared_ptr<Column> Engine::sqrt(const Column& col, DeviceType device) {
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::Metal, col.name() + "_sqrt");
        void* h_in = col.buffer() ? col.buffer()->native_handle() : nullptr;
        void* h_out = out->buffer() ? out->buffer()->native_handle() : nullptr;
        metal::sqrt_float(col.data<float>(), out->data<float>(), col.size(), h_in, h_out);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::CUDA, col.name() + "_sqrt");
        cuda::sqrt_float(col.data<float>(), out->data<float>(), col.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::HIP, col.name() + "_sqrt");
        hip::sqrt_float(col.data<float>(), out->data<float>(), col.size());
        return out;
    }
#endif

    (void)target;
    return cpu::sqrt(col);
}

std::shared_ptr<Column> Engine::exp(const Column& col, DeviceType device) {
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::Metal, col.name() + "_exp");
        void* h_in = col.buffer() ? col.buffer()->native_handle() : nullptr;
        void* h_out = out->buffer() ? out->buffer()->native_handle() : nullptr;
        metal::exp_float(col.data<float>(), out->data<float>(), col.size(), h_in, h_out);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::CUDA, col.name() + "_exp");
        cuda::exp_float(col.data<float>(), out->data<float>(), col.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::HIP, col.name() + "_exp");
        hip::exp_float(col.data<float>(), out->data<float>(), col.size());
        return out;
    }
#endif

    (void)target;
    return cpu::exp(col);
}

std::shared_ptr<Column> Engine::log(const Column& col, DeviceType device) {
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::Metal, col.name() + "_log");
        void* h_in = col.buffer() ? col.buffer()->native_handle() : nullptr;
        void* h_out = out->buffer() ? out->buffer()->native_handle() : nullptr;
        metal::log_float(col.data<float>(), out->data<float>(), col.size(), h_in, h_out);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::CUDA, col.name() + "_log");
        cuda::log_float(col.data<float>(), out->data<float>(), col.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::HIP, col.name() + "_log");
        hip::log_float(col.data<float>(), out->data<float>(), col.size());
        return out;
    }
#endif

    (void)target;
    return cpu::log(col);
}

// ==============================================================================
// Cumulative Operations
// ==============================================================================

std::shared_ptr<Column> Engine::cumsum(const Column& col, DeviceType device) {
    (void)device;
    return cpu::cumsum(col);
}

// ==============================================================================
// Binary Arithmetic
// ==============================================================================

std::shared_ptr<Column> Engine::add(const Column& a, const Column& b, DeviceType device) {
    DeviceType target = resolve_device(device, a);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available()) {
        if (a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
            auto out = Column::create(DataType::Float32, a.size(), DeviceType::Metal, a.name());
            void* h_a = a.buffer() ? a.buffer()->native_handle() : nullptr;
            void* h_b = b.buffer() ? b.buffer()->native_handle() : nullptr;
            void* h_o = out->buffer() ? out->buffer()->native_handle() : nullptr;

            metal::add_float(a.data<float>(), b.data<float>(), out->data<float>(), a.size(), h_a, h_b, h_o);
            return out;
        }
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available()) {
        if (a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
            auto out = Column::create(DataType::Float32, a.size(), DeviceType::CUDA, a.name());
            cuda::add_float(a.data<float>(), b.data<float>(), out->data<float>(), a.size());
            return out;
        }
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available()) {
        if (a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
            auto out = Column::create(DataType::Float32, a.size(), DeviceType::HIP, a.name());
            hip::add_float(a.data<float>(), b.data<float>(), out->data<float>(), a.size());
            return out;
        }
    }
#endif

    return cpu::add(a, b);
}

std::shared_ptr<Column> Engine::subtract(const Column& a, const Column& b, DeviceType device) {
    DeviceType target = resolve_device(device, a);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available()) {
        if (a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
            auto out = Column::create(DataType::Float32, a.size(), DeviceType::Metal, a.name() + "_sub");
            void* h_a = a.buffer() ? a.buffer()->native_handle() : nullptr;
            void* h_b = b.buffer() ? b.buffer()->native_handle() : nullptr;
            void* h_o = out->buffer() ? out->buffer()->native_handle() : nullptr;

            metal::subtract_float(a.data<float>(), b.data<float>(), out->data<float>(), a.size(), h_a, h_b, h_o);
            return out;
        }
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available()) {
        if (a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
            auto out = Column::create(DataType::Float32, a.size(), DeviceType::CUDA, a.name() + "_sub");
            cuda::subtract_float(a.data<float>(), b.data<float>(), out->data<float>(), a.size());
            return out;
        }
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available()) {
        if (a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
            auto out = Column::create(DataType::Float32, a.size(), DeviceType::HIP, a.name() + "_sub");
            hip::subtract_float(a.data<float>(), b.data<float>(), out->data<float>(), a.size());
            return out;
        }
    }
#endif

    return cpu::subtract(a, b);
}

std::shared_ptr<Column> Engine::multiply(const Column& a, const Column& b, DeviceType device) {
    DeviceType target = resolve_device(device, a);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available()) {
        if (a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
            auto out = Column::create(DataType::Float32, a.size(), DeviceType::Metal, a.name() + "_mul");
            void* h_a = a.buffer() ? a.buffer()->native_handle() : nullptr;
            void* h_b = b.buffer() ? b.buffer()->native_handle() : nullptr;
            void* h_o = out->buffer() ? out->buffer()->native_handle() : nullptr;

            metal::multiply_float(a.data<float>(), b.data<float>(), out->data<float>(), a.size(), h_a, h_b, h_o);
            return out;
        }
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available()) {
        if (a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
            auto out = Column::create(DataType::Float32, a.size(), DeviceType::CUDA, a.name() + "_mul");
            cuda::multiply_float(a.data<float>(), b.data<float>(), out->data<float>(), a.size());
            return out;
        }
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available()) {
        if (a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
            auto out = Column::create(DataType::Float32, a.size(), DeviceType::HIP, a.name() + "_mul");
            hip::multiply_float(a.data<float>(), b.data<float>(), out->data<float>(), a.size());
            return out;
        }
    }
#endif

    return cpu::multiply(a, b);
}

std::shared_ptr<Column> Engine::divide(const Column& a, const Column& b, DeviceType device) {
    DeviceType target = resolve_device(device, a);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available()) {
        if (a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
            auto out = Column::create(DataType::Float32, a.size(), DeviceType::Metal, a.name() + "_div");
            void* h_a = a.buffer() ? a.buffer()->native_handle() : nullptr;
            void* h_b = b.buffer() ? b.buffer()->native_handle() : nullptr;
            void* h_o = out->buffer() ? out->buffer()->native_handle() : nullptr;

            metal::divide_float(a.data<float>(), b.data<float>(), out->data<float>(), a.size(), h_a, h_b, h_o);
            return out;
        }
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available()) {
        if (a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
            auto out = Column::create(DataType::Float32, a.size(), DeviceType::CUDA, a.name() + "_div");
            cuda::divide_float(a.data<float>(), b.data<float>(), out->data<float>(), a.size());
            return out;
        }
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available()) {
        if (a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
            auto out = Column::create(DataType::Float32, a.size(), DeviceType::HIP, a.name() + "_div");
            hip::divide_float(a.data<float>(), b.data<float>(), out->data<float>(), a.size());
            return out;
        }
    }
#endif

    return cpu::divide(a, b);
}

std::shared_ptr<Column> Engine::modulo(const Column& a, const Column& b, DeviceType device) {
    DeviceType target = resolve_device(device, a);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available()) {
        if (a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
            auto out = Column::create(DataType::Float32, a.size(), DeviceType::Metal, a.name() + "_mod");
            void* h_a = a.buffer() ? a.buffer()->native_handle() : nullptr;
            void* h_b = b.buffer() ? b.buffer()->native_handle() : nullptr;
            void* h_o = out->buffer() ? out->buffer()->native_handle() : nullptr;

            metal::modulo_float(a.data<float>(), b.data<float>(), out->data<float>(), a.size(), h_a, h_b, h_o);
            return out;
        }
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available()) {
        if (a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
            auto out = Column::create(DataType::Float32, a.size(), DeviceType::CUDA, a.name() + "_mod");
            cuda::modulo_float(a.data<float>(), b.data<float>(), out->data<float>(), a.size());
            return out;
        }
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available()) {
        if (a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
            auto out = Column::create(DataType::Float32, a.size(), DeviceType::HIP, a.name() + "_mod");
            hip::modulo_float(a.data<float>(), b.data<float>(), out->data<float>(), a.size());
            return out;
        }
    }
#endif

    return cpu::modulo(a, b);
}

std::shared_ptr<Column> Engine::power(const Column& a, const Column& b, DeviceType device) {
    DeviceType target = resolve_device(device, a);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available()) {
        if (a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
            auto out = Column::create(DataType::Float32, a.size(), DeviceType::Metal, a.name() + "_pow");
            void* h_a = a.buffer() ? a.buffer()->native_handle() : nullptr;
            void* h_b = b.buffer() ? b.buffer()->native_handle() : nullptr;
            void* h_o = out->buffer() ? out->buffer()->native_handle() : nullptr;

            metal::power_float(a.data<float>(), b.data<float>(), out->data<float>(), a.size(), h_a, h_b, h_o);
            return out;
        }
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available()) {
        if (a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
            auto out = Column::create(DataType::Float32, a.size(), DeviceType::CUDA, a.name() + "_pow");
            cuda::power_float(a.data<float>(), b.data<float>(), out->data<float>(), a.size());
            return out;
        }
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available()) {
        if (a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
            auto out = Column::create(DataType::Float32, a.size(), DeviceType::HIP, a.name() + "_pow");
            hip::power_float(a.data<float>(), b.data<float>(), out->data<float>(), a.size());
            return out;
        }
    }
#endif

    return cpu::power(a, b);
}

// ==============================================================================
// Scalar Arithmetic
// ==============================================================================

std::shared_ptr<Column> Engine::add_scalar(const Column& col, double scalar, DeviceType device) {
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::Metal, col.name());
        void* h_in = col.buffer() ? col.buffer()->native_handle() : nullptr;
        void* h_out = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::add_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(),
                                col.size(), h_in, h_out);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::CUDA, col.name());
        cuda::add_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(), col.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::HIP, col.name());
        hip::add_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(), col.size());
        return out;
    }
#endif

    return cpu::add_scalar(col, scalar);
}

std::shared_ptr<Column> Engine::subtract_scalar(const Column& col, double scalar, DeviceType device) {
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::Metal, col.name() + "_sub");
        void* h_in = col.buffer() ? col.buffer()->native_handle() : nullptr;
        void* h_out = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::subtract_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(),
                                     col.size(), h_in, h_out);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::CUDA, col.name() + "_sub");
        cuda::subtract_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(), col.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::HIP, col.name() + "_sub");
        hip::subtract_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(), col.size());
        return out;
    }
#endif

    return cpu::subtract_scalar(col, scalar);
}

std::shared_ptr<Column> Engine::rsubtract_scalar(const Column& col, double scalar, DeviceType device) {
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::Metal, col.name() + "_rsub");
        void* h_in = col.buffer() ? col.buffer()->native_handle() : nullptr;
        void* h_out = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::rsubtract_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(),
                                      col.size(), h_in, h_out);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::CUDA, col.name() + "_rsub");
        cuda::rsubtract_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(), col.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::HIP, col.name() + "_rsub");
        hip::rsubtract_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(), col.size());
        return out;
    }
#endif

    return cpu::rsubtract_scalar(col, scalar);
}

std::shared_ptr<Column> Engine::multiply_scalar(const Column& col, double scalar, DeviceType device) {
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::Metal, col.name() + "_mul");
        void* h_in = col.buffer() ? col.buffer()->native_handle() : nullptr;
        void* h_out = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::multiply_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(),
                                     col.size(), h_in, h_out);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::CUDA, col.name() + "_mul");
        cuda::multiply_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(), col.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::HIP, col.name() + "_mul");
        hip::multiply_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(), col.size());
        return out;
    }
#endif

    return cpu::multiply_scalar(col, scalar);
}

std::shared_ptr<Column> Engine::divide_scalar(const Column& col, double scalar, DeviceType device) {
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::Metal, col.name() + "_div");
        void* h_in = col.buffer() ? col.buffer()->native_handle() : nullptr;
        void* h_out = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::divide_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(),
                                   col.size(), h_in, h_out);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::CUDA, col.name() + "_div");
        cuda::divide_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(), col.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::HIP, col.name() + "_div");
        hip::divide_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(), col.size());
        return out;
    }
#endif

    return cpu::divide_scalar(col, scalar);
}

std::shared_ptr<Column> Engine::rdivide_scalar(const Column& col, double scalar, DeviceType device) {
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::Metal, col.name() + "_rdiv");
        void* h_in = col.buffer() ? col.buffer()->native_handle() : nullptr;
        void* h_out = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::rdivide_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(),
                                    col.size(), h_in, h_out);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::CUDA, col.name() + "_rdiv");
        cuda::rdivide_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(), col.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::HIP, col.name() + "_rdiv");
        hip::rdivide_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(), col.size());
        return out;
    }
#endif

    return cpu::rdivide_scalar(col, scalar);
}

std::shared_ptr<Column> Engine::modulo_scalar(const Column& col, double scalar, DeviceType device) {
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::Metal, col.name() + "_mod");
        void* h_in = col.buffer() ? col.buffer()->native_handle() : nullptr;
        void* h_out = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::modulo_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(),
                                   col.size(), h_in, h_out);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::CUDA, col.name() + "_mod");
        cuda::modulo_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(), col.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::HIP, col.name() + "_mod");
        hip::modulo_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(), col.size());
        return out;
    }
#endif

    return cpu::modulo_scalar(col, scalar);
}

std::shared_ptr<Column> Engine::power_scalar(const Column& col, double scalar, DeviceType device) {
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::Metal, col.name() + "_pow");
        void* h_in = col.buffer() ? col.buffer()->native_handle() : nullptr;
        void* h_out = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::power_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(),
                                  col.size(), h_in, h_out);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::CUDA, col.name() + "_pow");
        cuda::power_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(), col.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::HIP, col.name() + "_pow");
        hip::power_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(), col.size());
        return out;
    }
#endif

    return cpu::power_scalar(col, scalar);
}

std::shared_ptr<Column> Engine::rpower_scalar(const Column& col, double scalar, DeviceType device) {
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::Metal, col.name() + "_rpow");
        void* h_in = col.buffer() ? col.buffer()->native_handle() : nullptr;
        void* h_out = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::rpower_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(),
                                   col.size(), h_in, h_out);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::CUDA, col.name() + "_rpow");
        cuda::rpower_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(), col.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::Float32, col.size(), DeviceType::HIP, col.name() + "_rpow");
        hip::rpower_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(), col.size());
        return out;
    }
#endif

    return cpu::rpower_scalar(col, scalar);
}

// ==============================================================================
// Comparisons (Scalar & Binary)
// ==============================================================================

std::shared_ptr<Column> Engine::greater_than(const Column& col, double threshold, DeviceType device) {
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::UInt8, col.size(), DeviceType::Metal, col.name() + "_gt");
        void* h_in = col.buffer() ? col.buffer()->native_handle() : nullptr;
        void* h_out = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::greater_than_float(col.data<float>(), static_cast<float>(threshold),
                                  out->data<uint8_t>(), col.size(), h_in, h_out);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::UInt8, col.size(), DeviceType::CUDA, col.name() + "_gt");
        cuda::greater_than_float(col.data<float>(), static_cast<float>(threshold),
                                 out->data<uint8_t>(), col.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::UInt8, col.size(), DeviceType::HIP, col.name() + "_gt");
        hip::greater_than_float(col.data<float>(), static_cast<float>(threshold),
                                 out->data<uint8_t>(), col.size());
        return out;
    }
#endif

    return cpu::greater_than(col, threshold);
}

std::shared_ptr<Column> Engine::greater_than(const Column& a, const Column& b, DeviceType device) {
    DeviceType target = resolve_device(device, a);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() &&
        a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
        auto out = Column::create(DataType::UInt8, a.size(), DeviceType::Metal, a.name() + "_gt");
        void* h_a = a.buffer() ? a.buffer()->native_handle() : nullptr;
        void* h_b = b.buffer() ? b.buffer()->native_handle() : nullptr;
        void* h_o = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::greater_than_binary_float(a.data<float>(), b.data<float>(), out->data<uint8_t>(),
                                         a.size(), h_a, h_b, h_o);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() &&
        a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
        auto out = Column::create(DataType::UInt8, a.size(), DeviceType::CUDA, a.name() + "_gt");
        cuda::greater_than_binary_float(a.data<float>(), b.data<float>(), out->data<uint8_t>(), a.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() &&
        a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
        auto out = Column::create(DataType::UInt8, a.size(), DeviceType::HIP, a.name() + "_gt");
        hip::greater_than_binary_float(a.data<float>(), b.data<float>(), out->data<uint8_t>(), a.size());
        return out;
    }
#endif

    return cpu::greater_than(a, b);
}

std::shared_ptr<Column> Engine::greater_equal(const Column& col, double threshold, DeviceType device) {
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::UInt8, col.size(), DeviceType::Metal, col.name() + "_ge");
        void* h_in = col.buffer() ? col.buffer()->native_handle() : nullptr;
        void* h_out = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::greater_equal_float(col.data<float>(), static_cast<float>(threshold),
                                   out->data<uint8_t>(), col.size(), h_in, h_out);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::UInt8, col.size(), DeviceType::CUDA, col.name() + "_ge");
        cuda::greater_equal_float(col.data<float>(), static_cast<float>(threshold),
                                  out->data<uint8_t>(), col.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::UInt8, col.size(), DeviceType::HIP, col.name() + "_ge");
        hip::greater_equal_float(col.data<float>(), static_cast<float>(threshold),
                                  out->data<uint8_t>(), col.size());
        return out;
    }
#endif

    return cpu::greater_equal(col, threshold);
}

std::shared_ptr<Column> Engine::greater_equal(const Column& a, const Column& b, DeviceType device) {
    DeviceType target = resolve_device(device, a);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() &&
        a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
        auto out = Column::create(DataType::UInt8, a.size(), DeviceType::Metal, a.name() + "_ge");
        void* h_a = a.buffer() ? a.buffer()->native_handle() : nullptr;
        void* h_b = b.buffer() ? b.buffer()->native_handle() : nullptr;
        void* h_o = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::greater_equal_binary_float(a.data<float>(), b.data<float>(), out->data<uint8_t>(),
                                          a.size(), h_a, h_b, h_o);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() &&
        a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
        auto out = Column::create(DataType::UInt8, a.size(), DeviceType::CUDA, a.name() + "_ge");
        cuda::greater_equal_binary_float(a.data<float>(), b.data<float>(), out->data<uint8_t>(), a.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() &&
        a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
        auto out = Column::create(DataType::UInt8, a.size(), DeviceType::HIP, a.name() + "_ge");
        hip::greater_equal_binary_float(a.data<float>(), b.data<float>(), out->data<uint8_t>(), a.size());
        return out;
    }
#endif

    return cpu::greater_equal(a, b);
}

std::shared_ptr<Column> Engine::less_than(const Column& col, double threshold, DeviceType device) {
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::UInt8, col.size(), DeviceType::Metal, col.name() + "_lt");
        void* h_in = col.buffer() ? col.buffer()->native_handle() : nullptr;
        void* h_out = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::less_than_float(col.data<float>(), static_cast<float>(threshold),
                               out->data<uint8_t>(), col.size(), h_in, h_out);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::UInt8, col.size(), DeviceType::CUDA, col.name() + "_lt");
        cuda::less_than_float(col.data<float>(), static_cast<float>(threshold),
                              out->data<uint8_t>(), col.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::UInt8, col.size(), DeviceType::HIP, col.name() + "_lt");
        hip::less_than_float(col.data<float>(), static_cast<float>(threshold),
                              out->data<uint8_t>(), col.size());
        return out;
    }
#endif

    return cpu::less_than(col, threshold);
}

std::shared_ptr<Column> Engine::less_than(const Column& a, const Column& b, DeviceType device) {
    DeviceType target = resolve_device(device, a);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() &&
        a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
        auto out = Column::create(DataType::UInt8, a.size(), DeviceType::Metal, a.name() + "_lt");
        void* h_a = a.buffer() ? a.buffer()->native_handle() : nullptr;
        void* h_b = b.buffer() ? b.buffer()->native_handle() : nullptr;
        void* h_o = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::less_than_binary_float(a.data<float>(), b.data<float>(), out->data<uint8_t>(),
                                      a.size(), h_a, h_b, h_o);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() &&
        a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
        auto out = Column::create(DataType::UInt8, a.size(), DeviceType::CUDA, a.name() + "_lt");
        cuda::less_than_binary_float(a.data<float>(), b.data<float>(), out->data<uint8_t>(), a.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() &&
        a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
        auto out = Column::create(DataType::UInt8, a.size(), DeviceType::HIP, a.name() + "_lt");
        hip::less_than_binary_float(a.data<float>(), b.data<float>(), out->data<uint8_t>(), a.size());
        return out;
    }
#endif

    return cpu::less_than(a, b);
}

std::shared_ptr<Column> Engine::less_equal(const Column& col, double threshold, DeviceType device) {
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::UInt8, col.size(), DeviceType::Metal, col.name() + "_le");
        void* h_in = col.buffer() ? col.buffer()->native_handle() : nullptr;
        void* h_out = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::less_equal_float(col.data<float>(), static_cast<float>(threshold),
                                out->data<uint8_t>(), col.size(), h_in, h_out);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::UInt8, col.size(), DeviceType::CUDA, col.name() + "_le");
        cuda::less_equal_float(col.data<float>(), static_cast<float>(threshold),
                               out->data<uint8_t>(), col.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::UInt8, col.size(), DeviceType::HIP, col.name() + "_le");
        hip::less_equal_float(col.data<float>(), static_cast<float>(threshold),
                               out->data<uint8_t>(), col.size());
        return out;
    }
#endif

    return cpu::less_equal(col, threshold);
}

std::shared_ptr<Column> Engine::less_equal(const Column& a, const Column& b, DeviceType device) {
    DeviceType target = resolve_device(device, a);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() &&
        a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
        auto out = Column::create(DataType::UInt8, a.size(), DeviceType::Metal, a.name() + "_le");
        void* h_a = a.buffer() ? a.buffer()->native_handle() : nullptr;
        void* h_b = b.buffer() ? b.buffer()->native_handle() : nullptr;
        void* h_o = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::less_equal_binary_float(a.data<float>(), b.data<float>(), out->data<uint8_t>(),
                                       a.size(), h_a, h_b, h_o);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() &&
        a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
        auto out = Column::create(DataType::UInt8, a.size(), DeviceType::CUDA, a.name() + "_le");
        cuda::less_equal_binary_float(a.data<float>(), b.data<float>(), out->data<uint8_t>(), a.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() &&
        a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
        auto out = Column::create(DataType::UInt8, a.size(), DeviceType::HIP, a.name() + "_le");
        hip::less_equal_binary_float(a.data<float>(), b.data<float>(), out->data<uint8_t>(), a.size());
        return out;
    }
#endif

    return cpu::less_equal(a, b);
}

std::shared_ptr<Column> Engine::equal(const Column& col, double threshold, DeviceType device) {
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::UInt8, col.size(), DeviceType::Metal, col.name() + "_eq");
        void* h_in = col.buffer() ? col.buffer()->native_handle() : nullptr;
        void* h_out = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::equal_float(col.data<float>(), static_cast<float>(threshold),
                           out->data<uint8_t>(), col.size(), h_in, h_out);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::UInt8, col.size(), DeviceType::CUDA, col.name() + "_eq");
        cuda::equal_float(col.data<float>(), static_cast<float>(threshold),
                          out->data<uint8_t>(), col.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::UInt8, col.size(), DeviceType::HIP, col.name() + "_eq");
        hip::equal_float(col.data<float>(), static_cast<float>(threshold),
                          out->data<uint8_t>(), col.size());
        return out;
    }
#endif

    return cpu::equal(col, threshold);
}

std::shared_ptr<Column> Engine::equal(const Column& col, const std::string& value, DeviceType) {
    return cpu::equal(col, value);
}

std::shared_ptr<Column> Engine::equal(const Column& a, const Column& b, DeviceType device) {
    DeviceType target = resolve_device(device, a);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() &&
        a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
        auto out = Column::create(DataType::UInt8, a.size(), DeviceType::Metal, a.name() + "_eq");
        void* h_a = a.buffer() ? a.buffer()->native_handle() : nullptr;
        void* h_b = b.buffer() ? b.buffer()->native_handle() : nullptr;
        void* h_o = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::equal_binary_float(a.data<float>(), b.data<float>(), out->data<uint8_t>(),
                                  a.size(), h_a, h_b, h_o);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() &&
        a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
        auto out = Column::create(DataType::UInt8, a.size(), DeviceType::CUDA, a.name() + "_eq");
        cuda::equal_binary_float(a.data<float>(), b.data<float>(), out->data<uint8_t>(), a.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() &&
        a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
        auto out = Column::create(DataType::UInt8, a.size(), DeviceType::HIP, a.name() + "_eq");
        hip::equal_binary_float(a.data<float>(), b.data<float>(), out->data<uint8_t>(), a.size());
        return out;
    }
#endif

    return cpu::equal(a, b);
}

std::shared_ptr<Column> Engine::not_equal(const Column& col, double threshold, DeviceType device) {
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::UInt8, col.size(), DeviceType::Metal, col.name() + "_ne");
        void* h_in = col.buffer() ? col.buffer()->native_handle() : nullptr;
        void* h_out = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::not_equal_float(col.data<float>(), static_cast<float>(threshold),
                               out->data<uint8_t>(), col.size(), h_in, h_out);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::UInt8, col.size(), DeviceType::CUDA, col.name() + "_ne");
        cuda::not_equal_float(col.data<float>(), static_cast<float>(threshold),
                              out->data<uint8_t>(), col.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() && col.type() == DataType::Float32) {
        auto out = Column::create(DataType::UInt8, col.size(), DeviceType::HIP, col.name() + "_ne");
        hip::not_equal_float(col.data<float>(), static_cast<float>(threshold),
                              out->data<uint8_t>(), col.size());
        return out;
    }
#endif

    return cpu::not_equal(col, threshold);
}

std::shared_ptr<Column> Engine::not_equal(const Column& col, const std::string& value, DeviceType) {
    return cpu::not_equal(col, value);
}

std::shared_ptr<Column> Engine::not_equal(const Column& a, const Column& b, DeviceType device) {
    DeviceType target = resolve_device(device, a);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available() &&
        a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
        auto out = Column::create(DataType::UInt8, a.size(), DeviceType::Metal, a.name() + "_ne");
        void* h_a = a.buffer() ? a.buffer()->native_handle() : nullptr;
        void* h_b = b.buffer() ? b.buffer()->native_handle() : nullptr;
        void* h_o = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::not_equal_binary_float(a.data<float>(), b.data<float>(), out->data<uint8_t>(),
                                      a.size(), h_a, h_b, h_o);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (target == DeviceType::CUDA && cuda::is_available() &&
        a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
        auto out = Column::create(DataType::UInt8, a.size(), DeviceType::CUDA, a.name() + "_ne");
        cuda::not_equal_binary_float(a.data<float>(), b.data<float>(), out->data<uint8_t>(), a.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (target == DeviceType::HIP && hip::is_available() &&
        a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
        auto out = Column::create(DataType::UInt8, a.size(), DeviceType::HIP, a.name() + "_ne");
        hip::not_equal_binary_float(a.data<float>(), b.data<float>(), out->data<uint8_t>(), a.size());
        return out;
    }
#endif

    return cpu::not_equal(a, b);
}

// ==============================================================================
// Compound Boolean & Bitwise (&, |, ~, ^)
// ==============================================================================

std::shared_ptr<Column> Engine::bitwise_and(const Column& a, const Column& b, DeviceType device) {
#ifdef OPENKL_ENABLE_METAL
    if (device == DeviceType::Metal && metal::is_available() &&
        (a.type() == DataType::UInt8 || a.type() == DataType::Bool) &&
        (b.type() == DataType::UInt8 || b.type() == DataType::Bool) &&
        a.size() == b.size()) {
        auto out = Column::create(a.type(), a.size(), DeviceType::Metal, a.name() + "_and");
        void* h_a = a.buffer() ? a.buffer()->native_handle() : nullptr;
        void* h_b = b.buffer() ? b.buffer()->native_handle() : nullptr;
        void* h_o = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::bitwise_and_u8(a.data<uint8_t>(), b.data<uint8_t>(), out->data<uint8_t>(),
                              a.size(), h_a, h_b, h_o);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (device == DeviceType::CUDA && cuda::is_available() &&
        (a.type() == DataType::UInt8 || a.type() == DataType::Bool) &&
        (b.type() == DataType::UInt8 || b.type() == DataType::Bool) &&
        a.size() == b.size()) {
        auto out = Column::create(a.type(), a.size(), DeviceType::CUDA, a.name() + "_and");
        cuda::bitwise_and_u8(a.data<uint8_t>(), b.data<uint8_t>(), out->data<uint8_t>(), a.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (device == DeviceType::HIP && hip::is_available() &&
        (a.type() == DataType::UInt8 || a.type() == DataType::Bool) &&
        (b.type() == DataType::UInt8 || b.type() == DataType::Bool) &&
        a.size() == b.size()) {
        auto out = Column::create(a.type(), a.size(), DeviceType::HIP, a.name() + "_and");
        hip::bitwise_and_u8(a.data<uint8_t>(), b.data<uint8_t>(), out->data<uint8_t>(), a.size());
        return out;
    }
#endif

    return cpu::bitwise_and(a, b);
}

std::shared_ptr<Column> Engine::bitwise_or(const Column& a, const Column& b, DeviceType device) {
#ifdef OPENKL_ENABLE_METAL
    if (device == DeviceType::Metal && metal::is_available() &&
        (a.type() == DataType::UInt8 || a.type() == DataType::Bool) &&
        (b.type() == DataType::UInt8 || b.type() == DataType::Bool) &&
        a.size() == b.size()) {
        auto out = Column::create(a.type(), a.size(), DeviceType::Metal, a.name() + "_or");
        void* h_a = a.buffer() ? a.buffer()->native_handle() : nullptr;
        void* h_b = b.buffer() ? b.buffer()->native_handle() : nullptr;
        void* h_o = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::bitwise_or_u8(a.data<uint8_t>(), b.data<uint8_t>(), out->data<uint8_t>(),
                             a.size(), h_a, h_b, h_o);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (device == DeviceType::CUDA && cuda::is_available() &&
        (a.type() == DataType::UInt8 || a.type() == DataType::Bool) &&
        (b.type() == DataType::UInt8 || b.type() == DataType::Bool) &&
        a.size() == b.size()) {
        auto out = Column::create(a.type(), a.size(), DeviceType::CUDA, a.name() + "_or");
        cuda::bitwise_or_u8(a.data<uint8_t>(), b.data<uint8_t>(), out->data<uint8_t>(), a.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (device == DeviceType::HIP && hip::is_available() &&
        (a.type() == DataType::UInt8 || a.type() == DataType::Bool) &&
        (b.type() == DataType::UInt8 || b.type() == DataType::Bool) &&
        a.size() == b.size()) {
        auto out = Column::create(a.type(), a.size(), DeviceType::HIP, a.name() + "_or");
        hip::bitwise_or_u8(a.data<uint8_t>(), b.data<uint8_t>(), out->data<uint8_t>(), a.size());
        return out;
    }
#endif

    return cpu::bitwise_or(a, b);
}

std::shared_ptr<Column> Engine::bitwise_xor(const Column& a, const Column& b, DeviceType device) {
#ifdef OPENKL_ENABLE_METAL
    if (device == DeviceType::Metal && metal::is_available() &&
        (a.type() == DataType::UInt8 || a.type() == DataType::Bool) &&
        (b.type() == DataType::UInt8 || b.type() == DataType::Bool) &&
        a.size() == b.size()) {
        auto out = Column::create(a.type(), a.size(), DeviceType::Metal, a.name() + "_xor");
        void* h_a = a.buffer() ? a.buffer()->native_handle() : nullptr;
        void* h_b = b.buffer() ? b.buffer()->native_handle() : nullptr;
        void* h_o = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::bitwise_xor_u8(a.data<uint8_t>(), b.data<uint8_t>(), out->data<uint8_t>(),
                              a.size(), h_a, h_b, h_o);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (device == DeviceType::CUDA && cuda::is_available() &&
        (a.type() == DataType::UInt8 || a.type() == DataType::Bool) &&
        (b.type() == DataType::UInt8 || b.type() == DataType::Bool) &&
        a.size() == b.size()) {
        auto out = Column::create(a.type(), a.size(), DeviceType::CUDA, a.name() + "_xor");
        cuda::bitwise_xor_u8(a.data<uint8_t>(), b.data<uint8_t>(), out->data<uint8_t>(), a.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (device == DeviceType::HIP && hip::is_available() &&
        (a.type() == DataType::UInt8 || a.type() == DataType::Bool) &&
        (b.type() == DataType::UInt8 || b.type() == DataType::Bool) &&
        a.size() == b.size()) {
        auto out = Column::create(a.type(), a.size(), DeviceType::HIP, a.name() + "_xor");
        hip::bitwise_xor_u8(a.data<uint8_t>(), b.data<uint8_t>(), out->data<uint8_t>(), a.size());
        return out;
    }
#endif

    return cpu::bitwise_xor(a, b);
}

std::shared_ptr<Column> Engine::bitwise_not(const Column& a, DeviceType device) {
#ifdef OPENKL_ENABLE_METAL
    if (device == DeviceType::Metal && metal::is_available() &&
        (a.type() == DataType::UInt8 || a.type() == DataType::Bool)) {
        auto out = Column::create(a.type(), a.size(), DeviceType::Metal, a.name() + "_not");
        void* h_a = a.buffer() ? a.buffer()->native_handle() : nullptr;
        void* h_o = out->buffer() ? out->buffer()->native_handle() : nullptr;

        metal::bitwise_not_u8(a.data<uint8_t>(), out->data<uint8_t>(), a.size(), h_a, h_o);
        return out;
    }
#endif

#ifdef OPENKL_ENABLE_CUDA
    if (device == DeviceType::CUDA && cuda::is_available() &&
        (a.type() == DataType::UInt8 || a.type() == DataType::Bool)) {
        auto out = Column::create(a.type(), a.size(), DeviceType::CUDA, a.name() + "_not");
        cuda::bitwise_not_u8(a.data<uint8_t>(), out->data<uint8_t>(), a.size());
        return out;
    }
#endif
#ifdef OPENKL_ENABLE_HIP
    if (device == DeviceType::HIP && hip::is_available() &&
        (a.type() == DataType::UInt8 || a.type() == DataType::Bool)) {
        auto out = Column::create(a.type(), a.size(), DeviceType::HIP, a.name() + "_not");
        hip::bitwise_not_u8(a.data<uint8_t>(), out->data<uint8_t>(), a.size());
        return out;
    }
#endif

    return cpu::bitwise_not(a);
}

// ==============================================================================
// Filtering
// ==============================================================================

std::vector<uint32_t> Engine::extract_matching_indices(const Column& mask) {
    return cpu::extract_matching_indices(mask);
}

std::shared_ptr<Column> Engine::filter_indices(const Column& col, const uint32_t* indices, size_t count) {
    return cpu::filter_indices(col, indices, count);
}

std::shared_ptr<Column> Engine::filter(const Column& col, const Column& mask) {
    return cpu::filter(col, mask);
}

} // namespace openkl
