#pragma once

#include "openkl/core/types.hpp"
#include <vector>
#include <cstdint>
#include <cstddef>
#include <string>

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

class DeviceDispatcher {
public:
    static DeviceDispatcher& instance();

    // Accelerator availability
    bool is_gpu_available() const;
    DeviceType primary_gpu_device() const;

    // Threshold management
    const DispatchThresholds& thresholds() const { return thresholds_; }
    void set_thresholds(size_t elem, size_t red, size_t gemm, size_t alloc);
    void reset_thresholds();

    // Intelligent hardware routing
    DeviceType resolve_creation_device(size_t total_elements, DataType dt) const;
    DeviceType resolve_op_device(OpCategory category, size_t total_elements, size_t flops = 0) const;

    static size_t compute_size(const std::vector<int64_t>& shape);

private:
    DeviceDispatcher();
    DispatchThresholds thresholds_;
};

} // namespace openkl
