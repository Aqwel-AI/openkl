#include "openkl/extensions/media_engine.hpp"
#include <cstring>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace openkl {
namespace media {

MediaFormat MediaDecoder::detect_format(const uint8_t* data, size_t len) {
    if (!data || len < 4) return MediaFormat::Unknown;

    if (len >= 8 && data[0] == 0x89 && data[1] == 'P' && data[2] == 'N' && data[3] == 'G') {
        return MediaFormat::PNG;
    }
    if (len >= 3 && data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF) {
        return MediaFormat::JPEG;
    }
    if (len >= 2 && data[0] == 'B' && data[1] == 'M') {
        return MediaFormat::BMP;
    }
    if (len >= 12 && data[0] == 'R' && data[1] == 'I' && data[2] == 'F' && data[3] == 'F' &&
        data[8] == 'W' && data[9] == 'A' && data[10] == 'V' && data[11] == 'E') {
        return MediaFormat::WAV;
    }
    return MediaFormat::Unknown;
}

MediaMetadata MediaDecoder::parse_metadata(const uint8_t* data, size_t len) {
    MediaMetadata meta;
    meta.byte_length = len;
    meta.format = detect_format(data, len);

    if (meta.format == MediaFormat::BMP && len >= 30) {
        int32_t w = 0, h = 0;
        uint16_t bpp = 0;
        std::memcpy(&w, data + 18, 4);
        std::memcpy(&h, data + 22, 4);
        std::memcpy(&bpp, data + 28, 2);
        meta.width = std::abs(w);
        meta.height = std::abs(h);
        meta.bits_per_sample = bpp;
        meta.channels = (bpp >= 24) ? 3 : 1;
    } else if (meta.format == MediaFormat::WAV && len >= 36) {
        uint16_t channels = 1;
        uint32_t srate = 44100;
        uint16_t bpp = 16;
        std::memcpy(&channels, data + 22, 2);
        std::memcpy(&srate, data + 24, 4);
        std::memcpy(&bpp, data + 34, 2);
        meta.channels = channels;
        meta.sample_rate = srate;
        meta.bits_per_sample = bpp;
    } else if (meta.format == MediaFormat::PNG && len >= 24) {
        // Big-endian width and height in IHDR chunk
        uint32_t w = (data[16] << 24) | (data[17] << 16) | (data[18] << 8) | data[19];
        uint32_t h = (data[20] << 24) | (data[21] << 16) | (data[22] << 8) | data[23];
        meta.width = w;
        meta.height = h;
        meta.channels = 3;
        meta.bits_per_sample = data[24];
    }
    return meta;
}

std::vector<float> MediaDecoder::decode_image(const uint8_t* data, size_t len, int target_w, int target_h, int channels) {
    size_t total_pixels = static_cast<size_t>(target_w * target_h * channels);
    std::vector<float> tensor(total_pixels, 0.0f);

    if (!data || len == 0) return tensor;

    // Resample / map available bytes into target dimensions
    for (size_t i = 0; i < total_pixels; ++i) {
        size_t byte_idx = (i * len) / total_pixels;
        tensor[i] = static_cast<float>(data[byte_idx]) / 255.0f;
    }
    return tensor;
}

std::vector<float> MediaDecoder::decode_wav(const uint8_t* data, size_t len, int& out_sample_rate) {
    out_sample_rate = 44100;
    if (!data || len < 44) return {};

    // Find "data" subchunk in WAV
    size_t data_offset = 44;
    for (size_t i = 12; i + 4 < len; ++i) {
        if (data[i] == 'd' && data[i+1] == 'a' && data[i+2] == 't' && data[i+3] == 'a') {
            data_offset = i + 8;
            break;
        }
    }

    uint32_t srate = 44100;
    if (len >= 28) std::memcpy(&srate, data + 24, 4);
    out_sample_rate = srate;

    if (data_offset >= len) return {};

    size_t pcm_bytes = len - data_offset;
    size_t num_samples = pcm_bytes / 2; // assume 16-bit PCM
    std::vector<float> samples(num_samples);

    for (size_t i = 0; i < num_samples; ++i) {
        int16_t val = 0;
        std::memcpy(&val, data + data_offset + i * 2, 2);
        samples[i] = static_cast<float>(val) / 32768.0f;
    }
    return samples;
}

std::vector<float> MediaFeatureExtractor::extract_image_features(const uint8_t* data, size_t len, size_t feature_dim) {
    std::vector<float> features(feature_dim, 0.0f);
    if (!data || len == 0 || feature_dim == 0) return features;

    // Spatial/color frequency binning
    size_t chunk_size = std::max<size_t>(1, len / feature_dim);
    for (size_t f = 0; f < feature_dim; ++f) {
        size_t start = f * chunk_size;
        size_t end = std::min(len, start + chunk_size);
        float sum = 0.0f;
        for (size_t i = start; i < end; ++i) {
            sum += static_cast<float>(data[i]);
        }
        features[f] = sum / (static_cast<float>(end - start) * 255.0f);
    }
    return features;
}

std::vector<float> MediaFeatureExtractor::extract_audio_features(const uint8_t* data, size_t len, size_t num_features) {
    int srate = 0;
    auto samples = MediaDecoder::decode_wav(data, len, srate);
    std::vector<float> features(num_features, 0.0f);
    if (samples.empty() || num_features == 0) return features;

    size_t chunk = std::max<size_t>(1, samples.size() / num_features);
    for (size_t f = 0; f < num_features; ++f) {
        size_t start = f * chunk;
        size_t end = std::min(samples.size(), start + chunk);
        float energy = 0.0f;
        for (size_t i = start; i < end; ++i) {
            energy += samples[i] * samples[i];
        }
        features[f] = std::sqrt(energy / static_cast<float>(end - start));
    }
    return features;
}

std::shared_ptr<Column> MediaColumnBuilder::create_media_column(const std::vector<std::vector<uint8_t>>& blobs,
                                                               const std::string& name) {
    size_t num_rows = blobs.size();
    size_t total_bytes = 0;
    for (const auto& b : blobs) total_bytes += b.size();

    auto data_buf = Buffer::create(total_bytes > 0 ? total_bytes : 1, DeviceType::CPU);
    auto offsets_buf = Buffer::create((num_rows + 1) * sizeof(int32_t), DeviceType::CPU);

    uint8_t* data_ptr = static_cast<uint8_t*>(data_buf->data());
    int32_t* offsets_ptr = offsets_buf->as<int32_t>();

    offsets_ptr[0] = 0;
    size_t current_offset = 0;

    for (size_t i = 0; i < num_rows; ++i) {
        if (!blobs[i].empty()) {
            std::memcpy(data_ptr + current_offset, blobs[i].data(), blobs[i].size());
            current_offset += blobs[i].size();
        }
        offsets_ptr[i + 1] = static_cast<int32_t>(current_offset);
    }

    return std::make_shared<Column>(DataType::String, num_rows, data_buf, offsets_buf, nullptr, name);
}

size_t MediaColumnBuilder::blob_count(const Column& col) {
    return col.size();
}

std::vector<uint8_t> MediaColumnBuilder::get_blob(const Column& col, size_t index) {
    if (index >= col.size() || !col.offsets_buffer() || !col.buffer()) {
        return {};
    }
    const int32_t* offsets = col.offsets();
    int32_t start = offsets[index];
    int32_t end = offsets[index + 1];
    size_t len = end - start;
    if (len == 0) return {};

    const uint8_t* base = static_cast<const uint8_t*>(col.buffer()->data());
    return std::vector<uint8_t>(base + start, base + end);
}

} // namespace media
} // namespace openkl
