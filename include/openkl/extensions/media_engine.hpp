#pragma once

#include "openkl/core/table.hpp"
#include "openkl/core/column.hpp"
#include <string>
#include <vector>
#include <memory>
#include <cstdint>

namespace openkl {
namespace media {

enum class MediaFormat {
    Unknown,
    PNG,
    JPEG,
    BMP,
    WAV
};

struct MediaMetadata {
    MediaFormat format{MediaFormat::Unknown};
    int width{0};
    int height{0};
    int channels{0};
    int sample_rate{0};
    int bits_per_sample{0};
    size_t byte_length{0};
};

class MediaDecoder {
public:
    static MediaFormat detect_format(const uint8_t* data, size_t len);
    static MediaMetadata parse_metadata(const uint8_t* data, size_t len);

    // Fast image decoding into normalized [0, 1] float tensor of size (target_w * target_h * channels)
    static std::vector<float> decode_image(const uint8_t* data, size_t len, int target_w = 32, int target_h = 32, int channels = 3);

    // Fast WAV audio decoding into normalized float samples [-1.0, 1.0]
    static std::vector<float> decode_wav(const uint8_t* data, size_t len, int& out_sample_rate);
};

class MediaFeatureExtractor {
public:
    // Extract compact color histogram / spatial grid embedding (e.g. 16 or 32 dimensions)
    static std::vector<float> extract_image_features(const uint8_t* data, size_t len, size_t feature_dim = 16);

    // Extract audio energy envelope / temporal spectral features
    static std::vector<float> extract_audio_features(const uint8_t* data, size_t len, size_t num_features = 16);
};

// Container for managing binary media columns using Arrow variable-length byte buffers
class MediaColumnBuilder {
public:
    static std::shared_ptr<Column> create_media_column(const std::vector<std::vector<uint8_t>>& blobs,
                                                       const std::string& name = "media");

    static size_t blob_count(const Column& col);
    static std::vector<uint8_t> get_blob(const Column& col, size_t index);
};

} // namespace media
} // namespace openkl
