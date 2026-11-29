#pragma once

#include "openkl/core/types.hpp"
#include "openkl/compute/ndarray.hpp"
#include <string>
#include <vector>
#include <memory>
#include <cstdint>

namespace openkl {
namespace media {

struct VideoInfo {
    int64_t num_frames = 0;
    int32_t width = 0;
    int32_t height = 0;
    int32_t channels = 3;
    double fps = 30.0;
    double duration_sec = 0.0;
    std::string codec = "RAW_RGB";
};

struct AudioInfo {
    int64_t num_samples = 0;
    int32_t sample_rate = 44100;
    int32_t channels = 1;
    double duration_sec = 0.0;
    int32_t bits_per_sample = 16;
    std::string format = "PCM";
};

class HardwareMediaDecoder {
public:
    HardwareMediaDecoder();
    ~HardwareMediaDecoder();

    // Video decoding directly into [Frames, Height, Width, Channels] NDArray
    static std::shared_ptr<NDArray> decode_video(const std::string& filepath,
                                                 int64_t max_frames = -1,
                                                 int32_t target_width = -1,
                                                 int32_t target_height = -1,
                                                 DataType dtype = DataType::Float32,
                                                 DeviceType device = DeviceType::CPU);

    static VideoInfo get_video_info(const std::string& filepath);

    // Audio decoding directly into [Channels, Samples] or [Samples] NDArray
    static std::shared_ptr<NDArray> decode_audio(const std::string& filepath,
                                                 int32_t target_sample_rate = -1,
                                                 int32_t target_channels = -1,
                                                 DataType dtype = DataType::Float32,
                                                 DeviceType device = DeviceType::CPU);

    static AudioInfo get_audio_info(const std::string& filepath);

    // Hardware acceleration telemetry
    static bool is_hardware_video_acceleration_available();
    static bool is_hardware_audio_acceleration_available();
    static std::string get_hardware_backend_name();

    // Synthetic media generators for unit testing and microbenchmarking
    static bool save_synthetic_wav(const std::string& filepath,
                                   int32_t sample_rate = 44100,
                                   double duration_sec = 1.0,
                                   float frequency_hz = 440.0f);

    static bool save_synthetic_video(const std::string& filepath,
                                     int32_t width = 128,
                                     int32_t height = 128,
                                     int64_t num_frames = 30,
                                     double fps = 30.0);

    // Memory buffer audio decoder
    static std::shared_ptr<NDArray> decode_audio_from_memory(const uint8_t* data, size_t length,
                                                             int32_t target_sample_rate = -1,
                                                             DeviceType device = DeviceType::CPU);
};

} // namespace media
} // namespace openkl
