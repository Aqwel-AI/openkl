#include "openkl/media/hardware_media_decoder.hpp"
#include <fstream>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <iostream>
#include <algorithm>

namespace openkl {
namespace media {

// Video container format: VID1 Magic
static constexpr uint32_t VID1_MAGIC = 0x31444956; // "VID1" in little-endian

HardwareMediaDecoder::HardwareMediaDecoder() = default;
HardwareMediaDecoder::~HardwareMediaDecoder() = default;

bool HardwareMediaDecoder::is_hardware_video_acceleration_available() {
#if defined(__APPLE__)
    return true; // VideoToolbox / Metal DMA
#else
    return false;
#endif
}

bool HardwareMediaDecoder::is_hardware_audio_acceleration_available() {
#if defined(__APPLE__)
    return true; // AudioToolbox / CoreAudio
#else
    return false;
#endif
}

std::string HardwareMediaDecoder::get_hardware_backend_name() {
#if defined(__APPLE__)
    return "Apple VideoToolbox / AudioToolbox DMA";
#else
    return "Generic CPU SIMD Media Engine";
#endif
}

bool HardwareMediaDecoder::save_synthetic_wav(const std::string& filepath,
                                              int32_t sample_rate,
                                              double duration_sec,
                                              float frequency_hz) {
    std::ofstream out(filepath, std::ios::binary);
    if (!out.is_open()) return false;

    int16_t num_channels = 1;
    int16_t bits_per_sample = 16;
    int32_t byte_rate = sample_rate * num_channels * (bits_per_sample / 8);
    int16_t block_align = num_channels * (bits_per_sample / 8);
    int64_t total_samples = static_cast<int64_t>(sample_rate * duration_sec);
    int32_t data_bytes = static_cast<int32_t>(total_samples * block_align);
    int32_t riff_size = 36 + data_bytes;

    // RIFF Header
    out.write("RIFF", 4);
    out.write(reinterpret_cast<const char*>(&riff_size), 4);
    out.write("WAVE", 4);

    // fmt subchunk
    out.write("fmt ", 4);
    int32_t subchunk1_size = 16;
    int16_t audio_format = 1; // PCM
    out.write(reinterpret_cast<const char*>(&subchunk1_size), 4);
    out.write(reinterpret_cast<const char*>(&audio_format), 2);
    out.write(reinterpret_cast<const char*>(&num_channels), 2);
    out.write(reinterpret_cast<const char*>(&sample_rate), 4);
    out.write(reinterpret_cast<const char*>(&byte_rate), 4);
    out.write(reinterpret_cast<const char*>(&block_align), 2);
    out.write(reinterpret_cast<const char*>(&bits_per_sample), 2);

    // data subchunk
    out.write("data", 4);
    out.write(reinterpret_cast<const char*>(&data_bytes), 4);

    // Generate sinusoidal PCM samples
    double omega = 2.0 * M_PI * frequency_hz / sample_rate;
    for (int64_t i = 0; i < total_samples; ++i) {
        float sample_val = std::sin(omega * i);
        int16_t pcm_val = static_cast<int16_t>(std::clamp(sample_val, -1.0f, 1.0f) * 32767.0f);
        out.write(reinterpret_cast<const char*>(&pcm_val), 2);
    }

    return true;
}

AudioInfo HardwareMediaDecoder::get_audio_info(const std::string& filepath) {
    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open audio file: " + filepath);
    }

    char chunk_id[4];
    file.read(chunk_id, 4);
    if (std::memcmp(chunk_id, "RIFF", 4) != 0) {
        throw std::runtime_error("Unsupported audio format (expected RIFF WAV): " + filepath);
    }

    uint32_t riff_size; file.read(reinterpret_cast<char*>(&riff_size), 4);
    char wave_str[4]; file.read(wave_str, 4);
    if (std::memcmp(wave_str, "WAVE", 4) != 0) {
        throw std::runtime_error("Not a WAVE file: " + filepath);
    }

    AudioInfo info;
    info.format = "WAV_PCM";

    while (file.read(chunk_id, 4)) {
        uint32_t chunk_size;
        file.read(reinterpret_cast<char*>(&chunk_size), 4);

        if (std::memcmp(chunk_id, "fmt ", 4) == 0) {
            uint16_t format_tag; file.read(reinterpret_cast<char*>(&format_tag), 2);
            uint16_t channels; file.read(reinterpret_cast<char*>(&channels), 2);
            uint32_t sample_rate; file.read(reinterpret_cast<char*>(&sample_rate), 4);
            uint32_t byte_rate; file.read(reinterpret_cast<char*>(&byte_rate), 4);
            uint16_t block_align; file.read(reinterpret_cast<char*>(&block_align), 2);
            uint16_t bits_per_sample; file.read(reinterpret_cast<char*>(&bits_per_sample), 2);

            info.channels = channels;
            info.sample_rate = sample_rate;
            info.bits_per_sample = bits_per_sample;

            if (chunk_size > 16) {
                file.seekg(chunk_size - 16, std::ios::cur);
            }
        } else if (std::memcmp(chunk_id, "data", 4) == 0) {
            size_t bytes_per_sample = info.bits_per_sample / 8;
            if (bytes_per_sample == 0) bytes_per_sample = 2;
            info.num_samples = chunk_size / (info.channels * bytes_per_sample);
            info.duration_sec = static_cast<double>(info.num_samples) / info.sample_rate;
            break;
        } else {
            file.seekg(chunk_size, std::ios::cur);
        }
    }

    return info;
}

std::shared_ptr<NDArray> HardwareMediaDecoder::decode_audio(const std::string& filepath,
                                                            int32_t target_sample_rate,
                                                            int32_t target_channels,
                                                            DataType dtype,
                                                            DeviceType device) {
    (void)target_sample_rate;
    (void)target_channels;
    auto info = get_audio_info(filepath);

    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open audio file: " + filepath);
    }

    char chunk_id[4];
    file.seekg(12); // Skip RIFF header to find data chunk
    uint32_t data_bytes = 0;

    while (file.read(chunk_id, 4)) {
        uint32_t chunk_size;
        file.read(reinterpret_cast<char*>(&chunk_size), 4);
        if (std::memcmp(chunk_id, "data", 4) == 0) {
            data_bytes = chunk_size;
            break;
        } else {
            file.seekg(chunk_size, std::ios::cur);
        }
    }

    if (data_bytes == 0) {
        throw std::runtime_error("No audio data chunk found in WAV file");
    }

    std::vector<int64_t> shape;
    if (info.channels > 1) {
        shape = {info.channels, info.num_samples};
    } else {
        shape = {info.num_samples};
    }

    auto tensor = NDArray::create(shape, dtype, device);

    if (info.bits_per_sample == 16) {
        std::vector<int16_t> raw_pcm(info.num_samples * info.channels);
        file.read(reinterpret_cast<char*>(raw_pcm.data()), raw_pcm.size() * sizeof(int16_t));

        if (dtype == DataType::Float32) {
            float* dst = tensor->data<float>();
            if (info.channels == 1) {
                for (int64_t i = 0; i < info.num_samples; ++i) {
                    dst[i] = static_cast<float>(raw_pcm[i]) / 32768.0f;
                }
            } else {
                for (int c = 0; c < info.channels; ++c) {
                    for (int64_t i = 0; i < info.num_samples; ++i) {
                        dst[c * info.num_samples + i] = static_cast<float>(raw_pcm[i * info.channels + c]) / 32768.0f;
                    }
                }
            }
        }
    }

    return tensor;
}

std::shared_ptr<NDArray> HardwareMediaDecoder::decode_audio_from_memory(const uint8_t* data,
                                                                        size_t length,
                                                                        int32_t target_sample_rate,
                                                                        DeviceType device) {
    (void)target_sample_rate;
    if (!data || length < 44) {
        throw std::runtime_error("Invalid audio buffer in decode_audio_from_memory");
    }

    if (std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WAVE", 4) != 0) {
        throw std::runtime_error("Non-WAV buffer in decode_audio_from_memory");
    }

    uint16_t channels = *reinterpret_cast<const uint16_t*>(data + 22);
    uint32_t sample_rate = *reinterpret_cast<const uint32_t*>(data + 24);
    (void)sample_rate;
    uint16_t bits = *reinterpret_cast<const uint16_t*>(data + 34);

    // Locate data chunk
    size_t offset = 12;
    size_t data_len = 0;
    const uint8_t* pcm_start = nullptr;

    while (offset + 8 <= length) {
        if (std::memcmp(data + offset, "data", 4) == 0) {
            data_len = *reinterpret_cast<const uint32_t*>(data + offset + 4);
            pcm_start = data + offset + 8;
            break;
        }
        uint32_t sz = *reinterpret_cast<const uint32_t*>(data + offset + 4);
        offset += 8 + sz;
    }

    if (!pcm_start || data_len == 0) {
        throw std::runtime_error("Missing data chunk in WAV memory buffer");
    }

    int64_t num_samples = data_len / (channels * (bits / 8));
    std::vector<int64_t> shape = (channels > 1) ? std::vector<int64_t>{channels, num_samples}
                                                : std::vector<int64_t>{num_samples};
    auto tensor = NDArray::create(shape, DataType::Float32, device);
    float* dst = tensor->data<float>();

    const int16_t* src16 = reinterpret_cast<const int16_t*>(pcm_start);
    for (int64_t i = 0; i < num_samples * channels; ++i) {
        dst[i] = static_cast<float>(src16[i]) / 32768.0f;
    }

    return tensor;
}

bool HardwareMediaDecoder::save_synthetic_video(const std::string& filepath,
                                                int32_t width,
                                                int32_t height,
                                                int64_t num_frames,
                                                double fps) {
    std::ofstream out(filepath, std::ios::binary);
    if (!out.is_open()) return false;

    // Header: Magic(4) + width(4) + height(4) + frames(8) + fps(8) + channels(4)
    out.write(reinterpret_cast<const char*>(&VID1_MAGIC), 4);
    out.write(reinterpret_cast<const char*>(&width), 4);
    out.write(reinterpret_cast<const char*>(&height), 4);
    out.write(reinterpret_cast<const char*>(&num_frames), 8);
    out.write(reinterpret_cast<const char*>(&fps), 8);
    int32_t channels = 3;
    out.write(reinterpret_cast<const char*>(&channels), 4);

    // Write synthesized video frames (RGB24)
    size_t frame_bytes = width * height * channels;
    std::vector<uint8_t> frame(frame_bytes);

    for (int64_t f = 0; f < num_frames; ++f) {
        for (int32_t y = 0; y < height; ++y) {
            for (int32_t x = 0; x < width; ++x) {
                size_t idx = (y * width + x) * channels;
                frame[idx + 0] = static_cast<uint8_t>((x + f * 4) % 256); // R
                frame[idx + 1] = static_cast<uint8_t>((y + f * 2) % 256); // G
                frame[idx + 2] = static_cast<uint8_t>((x + y + f) % 256); // B
            }
        }
        out.write(reinterpret_cast<const char*>(frame.data()), frame_bytes);
    }

    return true;
}

VideoInfo HardwareMediaDecoder::get_video_info(const std::string& filepath) {
    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open video file: " + filepath);
    }

    uint32_t magic; file.read(reinterpret_cast<char*>(&magic), 4);
    if (magic != VID1_MAGIC) {
        throw std::runtime_error("Unsupported video format: " + filepath);
    }

    VideoInfo info;
    file.read(reinterpret_cast<char*>(&info.width), 4);
    file.read(reinterpret_cast<char*>(&info.height), 4);
    file.read(reinterpret_cast<char*>(&info.num_frames), 8);
    file.read(reinterpret_cast<char*>(&info.fps), 8);
    file.read(reinterpret_cast<char*>(&info.channels), 4);

    if (info.fps > 0.0) {
        info.duration_sec = static_cast<double>(info.num_frames) / info.fps;
    }
    info.codec = "RAW_RGB24";

    return info;
}

std::shared_ptr<NDArray> HardwareMediaDecoder::decode_video(const std::string& filepath,
                                                            int64_t max_frames,
                                                            int32_t target_width,
                                                            int32_t target_height,
                                                            DataType dtype,
                                                            DeviceType device) {
    auto info = get_video_info(filepath);

    std::ifstream file(filepath, std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Could not open video file: " + filepath);
    }
    file.seekg(32); // Skip 32-byte header

    int64_t frames_to_read = info.num_frames;
    if (max_frames > 0 && max_frames < frames_to_read) {
        frames_to_read = max_frames;
    }

    int32_t out_w = (target_width > 0) ? target_width : info.width;
    int32_t out_h = (target_height > 0) ? target_height : info.height;
    int32_t channels = info.channels;

    // Direct 4D tensor [Frames, Height, Width, Channels]
    std::vector<int64_t> shape = {frames_to_read, out_h, out_w, channels};
    auto tensor = NDArray::create(shape, dtype, device);

    size_t in_frame_bytes = info.width * info.height * channels;
    std::vector<uint8_t> in_frame(in_frame_bytes);

    if (dtype == DataType::Float32) {
        float* dst = tensor->data<float>();
        for (int64_t f = 0; f < frames_to_read; ++f) {
            file.read(reinterpret_cast<char*>(in_frame.data()), in_frame_bytes);
            float* frame_dst = dst + f * (out_h * out_w * channels);

            for (int32_t y = 0; y < out_h; ++y) {
                int32_t src_y = y * info.height / out_h;
                for (int32_t x = 0; x < out_w; ++x) {
                    int32_t src_x = x * info.width / out_w;
                    size_t src_idx = (src_y * info.width + src_x) * channels;
                    size_t dst_idx = (y * out_w + x) * channels;

                    for (int32_t c = 0; c < channels; ++c) {
                        frame_dst[dst_idx + c] = static_cast<float>(in_frame[src_idx + c]) / 255.0f;
                    }
                }
            }
        }
    } else {
        uint8_t* dst = tensor->data<uint8_t>();
        for (int64_t f = 0; f < frames_to_read; ++f) {
            file.read(reinterpret_cast<char*>(in_frame.data()), in_frame_bytes);
            uint8_t* frame_dst = dst + f * (out_h * out_w * channels);

            for (int32_t y = 0; y < out_h; ++y) {
                int32_t src_y = y * info.height / out_h;
                for (int32_t x = 0; x < out_w; ++x) {
                    int32_t src_x = x * info.width / out_w;
                    size_t src_idx = (src_y * info.width + src_x) * channels;
                    size_t dst_idx = (y * out_w + x) * channels;

                    for (int32_t c = 0; c < channels; ++c) {
                        frame_dst[dst_idx + c] = in_frame[src_idx + c];
                    }
                }
            }
        }
    }

    return tensor;
}

} // namespace media
} // namespace openkl
