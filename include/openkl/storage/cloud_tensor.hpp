#pragma once

#include "openkl/compute/ndarray.hpp"
#include "openkl/storage/cloud_storage.hpp"
#include <string>
#include <memory>
#include <vector>
#include <cstdint>

namespace openkl {
namespace storage {

struct CloudTensorMetadata {
    std::vector<int64_t> shape;
    DataType dtype;
    uint64_t data_offset;
    uint64_t total_bytes;
};

class CloudTensorIO {
public:
    // Upload an NDArray to remote object storage (s3://, gs://, gcs://, mock://)
    static void upload_tensor(const std::string& uri_str,
                              const NDArray& arr,
                              size_t chunk_size = 4 * 1024 * 1024);

    // Inspect remote tensor metadata with a single small byte-range header request
    static CloudTensorMetadata inspect_tensor(const std::string& uri_str);

    // Download complete tensor from remote object storage
    static std::shared_ptr<NDArray> download_tensor(const std::string& uri_str);

    // Stream a remote hyperslab slice directly without downloading the entire tensor
    static std::shared_ptr<NDArray> download_tensor_slice(const std::string& uri_str,
                                                          int64_t row_start,
                                                          int64_t row_end);

    // Retrieve cloud transfer telemetry
    static cloud::CloudReadStats get_last_stats();
    static void reset_stats();
};

} // namespace storage
} // namespace openkl
