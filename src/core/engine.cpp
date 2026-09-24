#include "openkl/engine.hpp"
#include "cpu_engine.hpp"
#include <iostream>

#ifdef OPENKL_ENABLE_METAL
#include "../metal/metal_engine.h"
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
    return true; // placeholder for CUDA backend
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
    info += "CUDA + ";
#endif
    info += "CPU SIMD";
    return info;
}

DeviceType Engine::resolve_device(DeviceType req, const Column& col) {
    if (req == DeviceType::Auto) {
        if (col.device() == DeviceType::Metal && is_metal_available()) {
            return DeviceType::Metal;
        }
        if (is_metal_available() && col.size() >= 1024 &&
            (col.type() == DataType::Float32 || col.type() == DataType::Int32)) {
            return DeviceType::Metal;
        }
        return DeviceType::CPU;
    }
    return req;
}

double Engine::sum(const Column& col, DeviceType device) {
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

    return cpu::sum(col);
}

double Engine::mean(const Column& col, DeviceType device) {
    if (col.size() == 0) return 0.0;
    return sum(col, device) / static_cast<double>(col.size());
}

std::shared_ptr<Column> Engine::add(const Column& a, const Column& b, DeviceType device) {
    DeviceType target = resolve_device(device, a);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available()) {
        if (a.type() == DataType::Float32 && b.type() == DataType::Float32 && a.size() == b.size()) {
            auto out = Column::create(DataType::Float32, a.size(), DeviceType::Metal, a.name());
            void* h_a = a.buffer() ? a.buffer()->native_handle() : nullptr;
            void* h_b = b.buffer() ? b.buffer()->native_handle() : nullptr;
            void* h_o = out->buffer() ? out->buffer()->native_handle() : nullptr;

            metal::add_float(a.data<float>(), b.data<float>(), out->data<float>(), a.size(),
                             h_a, h_b, h_o);
            return out;
        }
    }
#endif

    return cpu::add(a, b);
}

std::shared_ptr<Column> Engine::add_scalar(const Column& col, double scalar, DeviceType device) {
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available()) {
        if (col.type() == DataType::Float32) {
            auto out = Column::create(DataType::Float32, col.size(), DeviceType::Metal, col.name());
            void* h_in = col.buffer() ? col.buffer()->native_handle() : nullptr;
            void* h_out = out->buffer() ? out->buffer()->native_handle() : nullptr;

            metal::add_scalar_float(col.data<float>(), static_cast<float>(scalar), out->data<float>(),
                                    col.size(), h_in, h_out);
            return out;
        }
    }
#endif

    return cpu::add_scalar(col, scalar);
}

std::shared_ptr<Column> Engine::greater_than(const Column& col, double threshold, DeviceType device) {
    DeviceType target = resolve_device(device, col);

#ifdef OPENKL_ENABLE_METAL
    if (target == DeviceType::Metal && metal::is_available()) {
        if (col.type() == DataType::Float32) {
            auto out = Column::create(DataType::UInt8, col.size(), DeviceType::Metal, col.name() + "_gt");
            void* h_in = col.buffer() ? col.buffer()->native_handle() : nullptr;
            void* h_out = out->buffer() ? out->buffer()->native_handle() : nullptr;

            metal::greater_than_float(col.data<float>(), static_cast<float>(threshold),
                                      out->data<uint8_t>(), col.size(), h_in, h_out);
            return out;
        }
    }
#endif

    return cpu::greater_than(col, threshold);
}

std::shared_ptr<Column> Engine::filter(const Column& col, const Column& mask) {
    return cpu::filter(col, mask);
}

} // namespace openkl
