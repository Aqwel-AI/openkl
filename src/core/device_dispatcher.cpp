#include "openkl/device/dispatcher.hpp"

#ifdef OPENKL_ENABLE_METAL
#include "../metal/metal_engine.h"
#endif

#ifdef OPENKL_ENABLE_CUDA
#include "../cuda/cuda_engine.h"
#endif
#ifdef OPENKL_ENABLE_HIP
#include "../hip/hip_engine.h"
#endif

#include <numeric>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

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
#ifdef OPENKL_ENABLE_HIP
    if (hip::is_available()) return true;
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
#ifdef OPENKL_ENABLE_HIP
    if (hip::is_available()) return DeviceType::HIP;
#endif
    return DeviceType::CPU;
}

void DeviceDispatcher::set_thresholds(size_t elem, size_t red, size_t gemm, size_t alloc) {
    std::lock_guard<std::mutex> lock(mutex_);
    thresholds_.elementwise_threshold = elem;
    thresholds_.reduction_threshold = red;
    thresholds_.gemm_threshold = gemm;
    thresholds_.allocation_threshold = alloc;
}

void DeviceDispatcher::reset_thresholds() {
    std::lock_guard<std::mutex> lock(mutex_);
    thresholds_ = DispatchThresholds{};
}

DispatchCostModel DeviceDispatcher::cost_model(DeviceType gpu) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto found = models_.find(gpu);
    return found == models_.end() ? DispatchCostModel{} : found->second;
}
void DeviceDispatcher::set_cost_model(DeviceType gpu, const DispatchCostModel& model) {
    if (gpu != DeviceType::Metal && gpu != DeviceType::CUDA && gpu != DeviceType::HIP)
        throw std::invalid_argument("A cost model must target Metal, CUDA, or HIP");
    choose(DispatchRequest{}, model); // Validate all rates before publishing them.
    std::lock_guard<std::mutex> lock(mutex_);
    models_[gpu] = model;
}
void DeviceDispatcher::reset_cost_models() {
    std::lock_guard<std::mutex> lock(mutex_);
    models_.clear();
}
size_t DeviceDispatcher::compute_size(const std::vector<int64_t>& shape) {
    bool zero = false;
    for (auto d : shape) {
        if (d < 0) throw std::invalid_argument("Negative shape dimension");
        zero |= d == 0;
    }
    if (zero) return 0;
    size_t size = 1;
    for (auto d : shape) {
        if (size > SIZE_MAX / static_cast<size_t>(d)) throw std::overflow_error("Shape size overflow");
        size *= static_cast<size_t>(d);
    }
    return size;
}

DeviceType DeviceDispatcher::resolve_creation_device(size_t total_elements, DataType dt) const {
    if (dt != DataType::Float32 && dt != DataType::Int32) return DeviceType::CPU;
    auto limits = thresholds();
    if (!is_gpu_available()) {
        return DeviceType::CPU;
    }
    // Sub-threshold small tensors stay on CPU to eliminate GPU driver launch latency
    if (total_elements < limits.allocation_threshold) {
        return DeviceType::CPU;
    }
    return primary_gpu_device();
}

DeviceType DeviceDispatcher::resolve_op_device(OpCategory category, size_t total_elements, size_t flops) const {
    auto limits = thresholds();
    if (!is_gpu_available()) {
        return DeviceType::CPU;
    }

    switch (category) {
        case OpCategory::Elementwise:
            if (total_elements >= limits.elementwise_threshold) {
                return primary_gpu_device();
            }
            return DeviceType::CPU;

        case OpCategory::Reduction:
            if (total_elements >= limits.reduction_threshold) {
                return primary_gpu_device();
            }
            return DeviceType::CPU;

        case OpCategory::GEMM:
            if (flops >= limits.gemm_threshold) {
                return primary_gpu_device();
            }
            return DeviceType::CPU;

        case OpCategory::Attention:
            // Attention is compute-bound quadratic / fused online softmax
            return primary_gpu_device();

        case OpCategory::Transform:
            if (total_elements >= limits.elementwise_threshold) {
                return primary_gpu_device();
            }
            return DeviceType::CPU;
    }

    return DeviceType::CPU;
}

DispatchDecision DeviceDispatcher::choose(const DispatchRequest& r, const DispatchCostModel& m) {
    auto positive = [](double x) { return std::isfinite(x) && x > 0; };
    if (!positive(m.cpu_gflops) || !positive(m.gpu_gflops) ||
        !positive(m.cpu_bandwidth_gbps) || !positive(m.gpu_bandwidth_gbps) ||
        !positive(m.transfer_bandwidth_gbps) || !std::isfinite(m.launch_ns) || m.launch_ns < 0)
        throw std::invalid_argument("Dispatch cost rates must be finite and positive");
    auto add = [](size_t a, size_t b) {
        if (a > SIZE_MAX - b) throw std::overflow_error("Dispatch byte count overflow");
        return a + b;
    };
    size_t bytes = r.output_bytes, upload = 0, download = 0;
    size_t memory = add(r.output_bytes, r.scratch_bytes);
    for (const auto& operand : r.operands) {
        bytes = add(bytes, operand.bytes);
        if (operand.device != r.gpu) {
            upload = add(upload, operand.bytes);
            memory = add(memory, operand.bytes);
        }
        if (operand.device != DeviceType::CPU && !operand.shared_with_cpu)
            download = add(download, operand.bytes);
    }
    DispatchDecision d;
    d.cpu_ns = std::max(r.flops / m.cpu_gflops, bytes / m.cpu_bandwidth_gbps)
               + download / m.transfer_bandwidth_gbps;
    d.gpu_ns = m.launch_ns + std::max(r.flops / m.gpu_gflops, bytes / m.gpu_bandwidth_gbps)
               + upload / m.transfer_bandwidth_gbps;
    const bool available = r.gpu == DeviceType::Metal || r.gpu == DeviceType::CUDA || r.gpu == DeviceType::HIP;
    if (r.requested == DeviceType::CPU) d.reason = "explicit CPU request";
    else if (!available) d.reason = "no available GPU";
    else if (!r.gpu_supported || !r.contiguous) d.reason = "unsupported GPU operation, dtype, or layout";
    else if (memory > r.available_gpu_bytes) d.reason = "insufficient GPU memory budget";
    else if (r.requested != DeviceType::Auto && r.requested != r.gpu)
        throw std::invalid_argument("Requested accelerator is unavailable");
    else if (r.requested == r.gpu || d.gpu_ns < d.cpu_ns) {
        d.device = r.gpu;
        d.transfer_bytes = upload;
        d.reason = r.requested == r.gpu ? "explicit GPU request" : "GPU has lower estimated total cost";
        return d;
    } else d.reason = "CPU has lower estimated total cost";
    d.transfer_bytes = download;
    return d;
}

} // namespace openkl
