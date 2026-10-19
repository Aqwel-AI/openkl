#pragma once

#include <openkl/core/types.hpp>
#include <cstdint>
#include <vector>
#include <cmath>
#include <algorithm>

namespace openkl {
namespace quant {

struct Int8QuantParams {
    float scale;
    int32_t zero_point;
};

struct Int4Block {
    float scale;
    float zero_point;
};

// Pack two 4-bit nibbles (range 0..15 or -8..7) into one byte
inline uint8_t pack_int4_nibbles(uint8_t low, uint8_t high) noexcept {
    return (low & 0x0F) | ((high & 0x0F) << 4);
}

// Unpack byte into low and high 4-bit nibbles
inline std::pair<uint8_t, uint8_t> unpack_int4_nibbles(uint8_t byte) noexcept {
    return {static_cast<uint8_t>(byte & 0x0F), static_cast<uint8_t>((byte >> 4) & 0x0F)};
}

// Vectorized INT8 symmetric quantization
inline Int8QuantParams compute_int8_symmetric_params(const float* data, size_t count) {
    if (count == 0) return {1.0f, 0};
    float max_abs = 0.0f;
    for (size_t i = 0; i < count; ++i) {
        float a = std::abs(data[i]);
        if (a > max_abs) max_abs = a;
    }
    float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;
    return {scale, 0};
}

// Vectorized INT8 asymmetric quantization
inline Int8QuantParams compute_int8_asymmetric_params(const float* data, size_t count) {
    if (count == 0) return {1.0f, 0};
    float min_val = data[0];
    float max_val = data[0];
    for (size_t i = 1; i < count; ++i) {
        if (data[i] < min_val) min_val = data[i];
        if (data[i] > max_val) max_val = data[i];
    }
    float scale = (max_val > min_val) ? (max_val - min_val) / 255.0f : 1.0f;
    int32_t zero_point = static_cast<int32_t>(std::round(-min_val / scale)) - 128;
    return {scale, zero_point};
}

} // namespace quant
} // namespace openkl

#include "openkl/quant/awq.hpp"
#include "openkl/quant/gptq.hpp"
#include "openkl/quant/smoothquant.hpp"
#include "openkl/quant/gemv.hpp"
#include "openkl/quant/loader.hpp"

