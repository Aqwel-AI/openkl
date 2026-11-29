#pragma once

#include "openkl/core/types.hpp"
#include <vector>
#include <cstdint>
#include <cstddef>
#include <string>
#include <mutex>
#include <map>

namespace openkl {

enum class OpCategory {
    Elementwise,
    Reduction,
    GEMM,
    Attention,
    Transform
};

struct DispatchThresholds {
    size_t elementwise_threshold = 65536; // Elements for vector math (add, mul, exp)
    size_t reduction_threshold   = 16384; // Elements for reductions (sum, mean, max)
    size_t gemm_threshold        = 262144;// FLOPs: 2 * M * N * K >= 262,144 (~ 64x64x64)
    size_t allocation_threshold  = 1024;  // Elements below which allocations remain on CPU
};

struct OperandPlacement {
    DeviceType device = DeviceType::CPU;
    size_t bytes = 0;
    bool shared_with_cpu = false;
};

// Rates are conservative estimates, not measurements. Callers can supply
// calibrated rates and use choose() without consulting hardware.
struct DispatchCostModel {
    double cpu_gflops = 20, gpu_gflops = 200;
    double cpu_bandwidth_gbps = 20, gpu_bandwidth_gbps = 80;
    double transfer_bandwidth_gbps = 12, launch_ns = 15000;
};
struct DispatchRequest {
    DeviceType requested = DeviceType::Auto;
    DeviceType gpu = DeviceType::CPU;
    DataType dtype = DataType::Float32;
    std::vector<OperandPlacement> operands;
    size_t flops = 0, output_bytes = 0, scratch_bytes = 0;
    size_t available_gpu_bytes = SIZE_MAX;
    bool gpu_supported = true, contiguous = true;
};
struct DispatchDecision {
    DeviceType device = DeviceType::CPU;
    double cpu_ns = 0, gpu_ns = 0;
    size_t transfer_bytes = 0;
    std::string reason;
};

class DeviceDispatcher {
public:
    static DeviceDispatcher& instance();

    // Accelerator availability
    bool is_gpu_available() const;
    DeviceType primary_gpu_device() const;

    // Threshold management
    DispatchThresholds thresholds() const { std::lock_guard<std::mutex> lock(mutex_); return thresholds_; }
    void set_thresholds(size_t elem, size_t red, size_t gemm, size_t alloc);
    void reset_thresholds();

    // Intelligent hardware routing
    DeviceType resolve_creation_device(size_t total_elements, DataType dt) const;
    DeviceType resolve_op_device(OpCategory category, size_t total_elements, size_t flops = 0) const;

    static DispatchDecision choose(const DispatchRequest& request, const DispatchCostModel& model = {});

    DispatchCostModel cost_model(DeviceType gpu) const;
    void set_cost_model(DeviceType gpu, const DispatchCostModel& model);
    void reset_cost_models();

    static size_t compute_size(const std::vector<int64_t>& shape);

private:
    DeviceDispatcher();
    DispatchThresholds thresholds_;
    std::map<DeviceType, DispatchCostModel> models_;
    mutable std::mutex mutex_;
};

} // namespace openkl
