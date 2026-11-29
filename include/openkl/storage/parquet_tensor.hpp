#pragma once

#include "openkl/compute/ndarray.hpp"
#include <string>
#include <vector>
#include <map>
#include <memory>
#include <cstdint>

namespace openkl {
namespace storage {

struct ParquetTensorInfo {
    std::string name;
    std::vector<int64_t> shape;
    DataType dtype;
    uint64_t offset;
    uint64_t bytes;
};

class ParquetTensorConnector {
public:
    // Write one or more NDArrays as named tensor columns into a compliant Parquet file
    static void write_parquet_tensors(const std::string& filepath,
                                      const std::map<std::string, std::shared_ptr<NDArray>>& tensors);

    // Read a multi-dimensional tensor column by name from a Parquet file
    static std::shared_ptr<NDArray> read_parquet_tensor(const std::string& filepath,
                                                        const std::string& tensor_name);

    // Inspect tensor columns and shapes embedded in a Parquet file
    static std::vector<ParquetTensorInfo> inspect_parquet_tensors(const std::string& filepath);
};

} // namespace storage
} // namespace openkl
