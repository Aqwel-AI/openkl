#pragma once

#include "openkl/core/column.hpp"
#include "openkl/core/types.hpp"
#include <memory>
#include <string>

namespace openkl {

class Engine {
public:
    static bool is_metal_available();
    static bool is_cuda_available();
    static bool is_hip_available();
    static std::string get_device_info();

    // Reductions & Statistics
    static double sum(const Column& col, DeviceType device = DeviceType::Auto);
    static double mean(const Column& col, DeviceType device = DeviceType::Auto);
    static double min(const Column& col, DeviceType device = DeviceType::Auto);
    static double max(const Column& col, DeviceType device = DeviceType::Auto);
    static double var(const Column& col, size_t ddof = 1, DeviceType device = DeviceType::Auto);
    static double std(const Column& col, size_t ddof = 1, DeviceType device = DeviceType::Auto);

    // Unary Math Functions
    static std::shared_ptr<Column> abs(const Column& col, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> sqrt(const Column& col, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> exp(const Column& col, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> log(const Column& col, DeviceType device = DeviceType::Auto);

    // Cumulative Operations
    static std::shared_ptr<Column> cumsum(const Column& col, DeviceType device = DeviceType::Auto);

    // Element-wise arithmetic
    static std::shared_ptr<Column> add(const Column& a, const Column& b, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> subtract(const Column& a, const Column& b, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> multiply(const Column& a, const Column& b, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> divide(const Column& a, const Column& b, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> modulo(const Column& a, const Column& b, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> power(const Column& a, const Column& b, DeviceType device = DeviceType::Auto);

    // Scalar arithmetic
    static std::shared_ptr<Column> add_scalar(const Column& col, double scalar, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> subtract_scalar(const Column& col, double scalar, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> rsubtract_scalar(const Column& col, double scalar, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> multiply_scalar(const Column& col, double scalar, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> divide_scalar(const Column& col, double scalar, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> rdivide_scalar(const Column& col, double scalar, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> modulo_scalar(const Column& col, double scalar, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> power_scalar(const Column& col, double scalar, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> rpower_scalar(const Column& col, double scalar, DeviceType device = DeviceType::Auto);

    // Comparisons (scalar & binary)
    static std::shared_ptr<Column> greater_than(const Column& col, double threshold, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> greater_than(const Column& a, const Column& b, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> greater_equal(const Column& col, double threshold, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> greater_equal(const Column& a, const Column& b, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> less_than(const Column& col, double threshold, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> less_than(const Column& a, const Column& b, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> less_equal(const Column& col, double threshold, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> less_equal(const Column& a, const Column& b, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> equal(const Column& col, double threshold, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> equal(const Column& col, const std::string& value, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> equal(const Column& a, const Column& b, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> not_equal(const Column& col, double threshold, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> not_equal(const Column& col, const std::string& value, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> not_equal(const Column& a, const Column& b, DeviceType device = DeviceType::Auto);

    // Compound Boolean & Bitwise
    static std::shared_ptr<Column> bitwise_and(const Column& a, const Column& b, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> bitwise_or(const Column& a, const Column& b, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> bitwise_xor(const Column& a, const Column& b, DeviceType device = DeviceType::Auto);
    static std::shared_ptr<Column> bitwise_not(const Column& a, DeviceType device = DeviceType::Auto);

    // Filtering
    static std::vector<uint32_t> extract_matching_indices(const Column& mask);
    static std::shared_ptr<Column> filter_indices(const Column& col, const uint32_t* indices, size_t count);
    static std::shared_ptr<Column> filter(const Column& col, const Column& mask);

private:
    static DeviceType resolve_device(DeviceType req, const Column& col);
};

} // namespace openkl
