#pragma once

#include <openkl/core/types.hpp>
#include <cstdint>
#include <cmath>

namespace openkl {
namespace fp8 {

inline fp8_e4m3_t float_to_e4m3(float f) noexcept {
    return fp8_e4m3_t(f);
}

inline float e4m3_to_float(fp8_e4m3_t val) noexcept {
    return static_cast<float>(val);
}

inline fp8_e5m2_t float_to_e5m2(float f) noexcept {
    return fp8_e5m2_t(f);
}

inline float e5m2_to_float(fp8_e5m2_t val) noexcept {
    return static_cast<float>(val);
}

} // namespace fp8
} // namespace openkl
