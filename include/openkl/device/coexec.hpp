#pragma once

#include "openkl/core/types.hpp"
#include <memory>
#include <utility>

namespace openkl {

class NDArray;

class DeviceCoExecutionManager {
public:
    static DeviceCoExecutionManager& instance();

    // Device promotion hierarchy: CUDA/Metal (GPU) > CPU
    static DeviceType promote_device(DeviceType d1, DeviceType d2);

    // Prepare operands for heterogeneous binary operation
    // Returns aligned copies/views on target device and target device enum
    std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>>
    prepare_operands(const NDArray& a, const NDArray& b, DeviceType target_dev) const;

    // Co-execution helper returning optimal target device and aligned operands
    struct CoExecContext {
        DeviceType target_device;
        std::shared_ptr<NDArray> operand_a;
        std::shared_ptr<NDArray> operand_b;
    };

    CoExecContext align_operands(const NDArray& a, const NDArray& b) const;

private:
    DeviceCoExecutionManager() = default;
};

} // namespace openkl
