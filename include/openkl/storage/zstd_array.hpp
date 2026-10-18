#pragma once

#include "openkl/compute/ndarray.hpp"
#include <string>
#include <vector>
#include <memory>
#include <cstdint>

namespace openkl {
namespace storage {

struct ZstdHeaderInfo {
    std::vector<int64_t> shape;
    DataType dtype;
    uint64_t uncompressed_bytes;
    uint64_t compressed_bytes;
    bool byte_shuffled;
    uint32_t block_size;
};

class ZstdArrayConnector {
public:
    // Byte-shuffle transpose filter for high entropy reduction on float/int arrays
    static void byte_shuffle(const uint8_t* src, uint8_t* dst, size_t num_elements, size_t element_size);
    static void byte_unshuffle(const uint8_t* src, uint8_t* dst, size_t num_elements, size_t element_size);

    // Save array to SIMD Zstandard-compressed tensor archive (.zst_arr or .knpzstd)
    static void save_zstd(const std::string& filepath,
                          const NDArray& arr,
                          int compression_level = 3,
                          bool use_byte_shuffle = true);

    // Load array from SIMD Zstandard-compressed tensor archive
    static std::shared_ptr<NDArray> load_zstd(const std::string& filepath);

    // Inspect metadata header of compressed tensor archive without full decompression
    static ZstdHeaderInfo inspect_zstd(const std::string& filepath);

    // In-memory compression & decompression
    static std::vector<uint8_t> compress_to_buffer(const NDArray& arr,
                                                   int compression_level = 3,
                                                   bool use_byte_shuffle = true);

    static std::shared_ptr<NDArray> decompress_from_buffer(const uint8_t* data, size_t size);
};

} // namespace storage
} // namespace openkl
