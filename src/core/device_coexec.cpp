#include "openkl/device/coexec.hpp"
#include "openkl/compute/ndarray.hpp"
#include <cstring>

namespace openkl {

DeviceCoExecutionManager& DeviceCoExecutionManager::instance() {
    static DeviceCoExecutionManager s_instance;
    return s_instance;
}

DeviceType DeviceCoExecutionManager::promote_device(DeviceType d1, DeviceType d2) {
    if (d1 == d2) return d1;
    // GPU always takes precedence over CPU
    if (d1 == DeviceType::CUDA || d2 == DeviceType::CUDA) return DeviceType::CUDA;
    if (d1 == DeviceType::HIP || d2 == DeviceType::HIP) return DeviceType::HIP;
    if (d1 == DeviceType::Metal || d2 == DeviceType::Metal) return DeviceType::Metal;
    if (d1 == DeviceType::Auto) return d2;
    if (d2 == DeviceType::Auto) return d1;
    return DeviceType::CPU;
}

std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>>
DeviceCoExecutionManager::prepare_operands(const NDArray& a, const NDArray& b, DeviceType target_dev) const {
    std::shared_ptr<NDArray> res_a;
    std::shared_ptr<NDArray> res_b;

    auto align = [target_dev](const NDArray& array) {
        auto owner = std::const_pointer_cast<NDArray>(array.shared_from_this());
        if (array.device() == target_dev) return owner;
        if (target_dev == DeviceType::CPU && array.buffer() && array.buffer()->native_handle()) {
            // Shared/managed storage can be read by the CPU after its fences.
            // Give the logical view CPU placement while retaining the allocation.
            auto storage = array.buffer();
            auto view = Buffer::from_unowned(storage->data(), storage->size(), DeviceType::CPU, [storage] {});
            return NDArray::from_buffer(view, array.shape(), array.strides(), array.offset_bytes(), array.dtype(), owner);
        }
        return array.to_device(target_dev);
    };
    res_a = align(a);
    res_b = align(b);

    return {res_a, res_b};
}

DeviceCoExecutionManager::CoExecContext
DeviceCoExecutionManager::align_operands(const NDArray& a, const NDArray& b) const {
    DeviceType target_dev = promote_device(a.device(), b.device());
    auto [op_a, op_b] = prepare_operands(a, b, target_dev);
    return CoExecContext{target_dev, op_a, op_b};
}

} // namespace openkl
