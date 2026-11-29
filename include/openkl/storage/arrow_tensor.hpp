#pragma once

#include "openkl/compute/ndarray.hpp"
#include <string>
#include <vector>
#include <memory>
#include <cstdint>

namespace openkl {
namespace storage {

struct ArrowTensorMetadata {
    std::vector<int64_t> shape;
    std::vector<int64_t> strides;
    std::vector<std::string> dim_names;
    DataType dtype;
    uint64_t body_bytes;
};

class ArrowTensorBridge {
public:
    // Serialize NDArray to Apache Arrow IPC stream message bytes
    static std::vector<uint8_t> to_arrow_ipc(const NDArray& arr,
                                             const std::vector<std::string>& dim_names = {});

    // Save NDArray as Apache Arrow IPC Tensor stream file
    static void to_arrow_ipc_file(const std::string& filepath,
                                  const NDArray& arr,
                                  const std::vector<std::string>& dim_names = {});

    // Deserialize Apache Arrow IPC stream message bytes to NDArray
    static std::shared_ptr<NDArray> from_arrow_ipc(const void* data, size_t size);

    // Load NDArray from Apache Arrow IPC Tensor stream file
    static std::shared_ptr<NDArray> from_arrow_ipc_file(const std::string& filepath);

    // Inspect Arrow Tensor IPC header metadata without copying the body
    static ArrowTensorMetadata inspect_arrow_ipc(const void* data, size_t size);
};

} // namespace storage
} // namespace openkl
