#pragma once

#include "openkl/compute/ndarray.hpp"
#include <string>
#include <vector>
#include <map>
#include <memory>
#include <cstdint>

namespace openkl {
namespace storage {

struct HDF5DatasetInfo {
    std::string path;
    std::vector<int64_t> shape;
    DataType dtype;
    uint64_t data_offset;
    uint64_t data_bytes;
};

class HDF5Connector {
public:
    // Write compliant scientific HDF5 multi-dataset container file
    static void write_hdf5(const std::string& filepath,
                           const std::map<std::string, std::shared_ptr<NDArray>>& datasets);

    // Inspect datasets contained within an HDF5 file
    static std::vector<HDF5DatasetInfo> inspect_hdf5(const std::string& filepath);

    // Load a dataset from an HDF5 container file with zero-copy mmap
    static std::shared_ptr<NDArray> read_hdf5(const std::string& filepath,
                                             const std::string& dataset_name);

    // Slice read a contiguous subset of rows without reading the entire dataset
    static std::shared_ptr<NDArray> read_hdf5_slice(const std::string& filepath,
                                                   const std::string& dataset_name,
                                                   int64_t row_start,
                                                   int64_t row_end);
};

} // namespace storage
} // namespace openkl
