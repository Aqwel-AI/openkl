#include "openkl/device/dispatcher.hpp"

#ifdef OPENKL_ENABLE_METAL
#include "../metal/metal_engine.h"
#endif

#ifdef OPENKL_ENABLE_CUDA
#include "../cuda/cuda_engine.h"
#endif

#include <numeric>
#include <algorithm>

namespace openkl {

DeviceDispatcher::DeviceDispatcher() {
    thresholds_ = DispatchThresholds{};
}

DeviceDispatcher& DeviceDispatcher::instance() {
    static DeviceDispatcher s_instance;
    return s_instance;
}

bool DeviceDispatcher::is_gpu_available() const {
#ifdef OPENKL_ENABLE_METAL
    if (metal::is_available()) return true;
#endif
#ifdef OPENKL_ENABLE_CUDA
    if (cuda::is_available()) return true;
#endif
    return false;
}

DeviceType DeviceDispatcher::primary_gpu_device() const {
#ifdef OPENKL_ENABLE_METAL
    if (metal::is_available()) return DeviceType::Metal;
#endif
#ifdef OPENKL_ENABLE_CUDA
    if (cuda::is_available()) return DeviceType::CUDA;
#endif
    return DeviceType::CPU;
}

void DeviceDispatcher::set_thresholds(size_t elem, size_t red, size_t gemm, size_t alloc) {
    thresholds_.elementwise_threshold = elem;
    thresholds_.reduction_threshold = red;
    thresholds_.gemm_threshold = gemm;
    thresholds_.allocation_threshold = alloc;
}

void DeviceDispatcher::reset_thresholds() {
    thresholds_ = DispatchThresholds{};
}

size_t DeviceDispatcher::compute_size(const std::vector<int64_t>& shape) {
    if (shape.empty()) return 0;
    size_t sz = 1;
    for (auto d : shape) {
        if (d > 0) sz *= static_cast<size_t>(d);
    }
    return sz;
}

DeviceType DeviceDispatcher::resolve_creation_device(size_t total_elements, DataType dt) const {
    (void)dt;
    if (!is_gpu_available()) {
        return DeviceType::CPU;
    }
    // Sub-threshold small tensors stay on CPU to eliminate GPU driver launch latency
    if (total_elements < thresholds_.allocation_threshold) {
        return DeviceType::CPU;
    }
    return primary_gpu_device();
}

DeviceType DeviceDispatcher::resolve_op_device(OpCategory category, size_t total_elements, size_t flops) const {
    if (!is_gpu_available()) {
        return DeviceType::CPU;
    }

    switch (category) {
        case OpCategory::Elementwise:
            if (total_elements >= thresholds_.elementwise_threshold) {
                return primary_gpu_device();
            }
            return DeviceType::CPU;

        case OpCategory::Reduction:
            if (total_elements >= thresholds_.reduction_threshold) {
                return primary_gpu_device();
            }
            return DeviceType::CPU;

        case OpCategory::GEMM:
            if (flops >= thresholds_.gemm_threshold) {
                return primary_gpu_device();
            }
            return DeviceType::CPU;

        case OpCategory::Attention:
            // Attention is compute-bound quadratic / fused online softmax
            return primary_gpu_device();

        case OpCategory::Transform:
            if (total_elements >= thresholds_.elementwise_threshold) {
                return primary_gpu_device();
            }
            return DeviceType::CPU;
    }

    return DeviceType::CPU;
}

} // namespace openkl
