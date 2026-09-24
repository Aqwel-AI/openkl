#pragma once

#include "column.hpp"
#include "types.hpp"
#include <memory>
#include <string>

namespace openkl {

class Engine {
public:
    static bool is_metal_available();
    static bool is_cuda_available();
    static std::string get_device_info();

    // Reductions
    static double sum(const Column& col, DeviceType device = DeviceType::Auto);
    static double mean(const Column& col, DeviceType device = DeviceType::Auto);

    // Element-wise arithmetic
    static std::shared_ptr<Column> add(const Column& a, const Column& b, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> add_scalar(const Column& col, double scalar, DeviceType device = DeviceType::Auto);

    // Filtering & comparison
    static std::shared_ptr<Column> greater_than(const Column& col, double threshold, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> filter(const Column& col, const Column& mask);

private:
    static DeviceType resolve_device(DeviceType req, const Column& col);
};

} // namespace openkl
