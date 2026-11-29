#pragma once

#include <cstdint>
#include <string>
#include <stdexcept>

#include <cstring>
#include <cmath>
#include <type_traits>

namespace openkl {

#if defined(__ARM_FP16_FORMAT_IEEE) && defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
// GCC's ARM format macros can exist even when its C++ front end does not
// recognize the _Float16 spelling. __fp16 is its supported IEEE half type.
typedef __fp16 fp16_t;
#define OPENKL_HAS_NATIVE_FP16 1
#elif defined(__FLT16_MANT_DIG__) || (defined(__clang__) && defined(__aarch64__))
typedef _Float16 fp16_t;
#define OPENKL_HAS_NATIVE_FP16 1
#elif defined(__ARM_FP16_FORMAT_IEEE)
// GCC 12 on AArch64 provides __fp16 but not the _Float16 spelling. The ARM
// format macro describes its IEEE storage format, not _Float16 availability.
typedef __fp16 fp16_t;
#define OPENKL_HAS_NATIVE_FP16 1
#else
typedef uint16_t fp16_t;
#define OPENKL_HAS_NATIVE_FP16 0
#endif

// Brain Floating Point (bfloat16): 1 sign bit, 8 exponent bits, 7 mantissa bits
struct alignas(2) bf16_t {
    uint16_t bits;

    bf16_t() noexcept : bits(0) {}
    explicit bf16_t(uint16_t b) noexcept : bits(b) {}

    bf16_t(float f) noexcept {
        uint32_t u;
        std::memcpy(&u, &f, sizeof(u));
        uint32_t lsb = (u >> 16) & 1;
        uint32_t rounding_bias = 0x7FFF + lsb;
        u += rounding_bias;
        bits = static_cast<uint16_t>(u >> 16);
    }

    explicit bf16_t(double d) noexcept : bf16_t(static_cast<float>(d)) {}

    operator float() const noexcept {
        uint32_t u = static_cast<uint32_t>(bits) << 16;
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }
};

inline bf16_t operator+(bf16_t a, bf16_t b) noexcept { return bf16_t(static_cast<float>(a) + static_cast<float>(b)); }
inline bf16_t operator-(bf16_t a, bf16_t b) noexcept { return bf16_t(static_cast<float>(a) - static_cast<float>(b)); }
inline bf16_t operator*(bf16_t a, bf16_t b) noexcept { return bf16_t(static_cast<float>(a) * static_cast<float>(b)); }
inline bf16_t operator/(bf16_t a, bf16_t b) noexcept { return bf16_t(static_cast<float>(a) / static_cast<float>(b)); }
inline bool operator==(bf16_t a, bf16_t b) noexcept { return static_cast<float>(a) == static_cast<float>(b); }
inline bool operator!=(bf16_t a, bf16_t b) noexcept { return static_cast<float>(a) != static_cast<float>(b); }
inline bool operator<(bf16_t a, bf16_t b) noexcept { return static_cast<float>(a) < static_cast<float>(b); }
inline bool operator<=(bf16_t a, bf16_t b) noexcept { return static_cast<float>(a) <= static_cast<float>(b); }
inline bool operator>(bf16_t a, bf16_t b) noexcept { return static_cast<float>(a) > static_cast<float>(b); }
inline bool operator>=(bf16_t a, bf16_t b) noexcept { return static_cast<float>(a) >= static_cast<float>(b); }

// Microscaling FP8 E4M3 (1 sign, 4 exponent bias 7, 3 mantissa)
struct alignas(1) fp8_e4m3_t {
    uint8_t bits;
    fp8_e4m3_t() noexcept : bits(0) {}
    explicit fp8_e4m3_t(uint8_t b) noexcept : bits(b) {}

    explicit fp8_e4m3_t(float f) noexcept {
        uint32_t u;
        std::memcpy(&u, &f, sizeof(u));
        uint32_t sign = (u >> 24) & 0x80;
        int32_t exp = static_cast<int32_t>((u >> 23) & 0xFF) - 127 + 7;
        uint32_t mant = (u & 0x7FFFFF) >> 20;
        if (exp <= 0) {
            bits = static_cast<uint8_t>(sign);
        } else if (exp >= 15) {
            bits = static_cast<uint8_t>(sign | 0x7E);
        } else {
            bits = static_cast<uint8_t>(sign | (exp << 3) | (mant & 0x07));
        }
    }

    explicit fp8_e4m3_t(double d) noexcept : fp8_e4m3_t(static_cast<float>(d)) {}

    operator float() const noexcept {
        if ((bits & 0x7F) == 0) return (bits & 0x80) ? -0.0f : 0.0f;
        uint32_t sign = static_cast<uint32_t>(bits & 0x80) << 24;
        int32_t exp = static_cast<int32_t>((bits >> 3) & 0x0F);
        uint32_t mant = static_cast<uint32_t>(bits & 0x07);
        if (exp == 0) {
            float f = (mant / 8.0f) * std::ldexp(1.0f, -6);
            return (bits & 0x80) ? -f : f;
        }
        uint32_t u = sign | (static_cast<uint32_t>(exp - 7 + 127) << 23) | (mant << 20);
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }
};

inline fp8_e4m3_t operator+(fp8_e4m3_t a, fp8_e4m3_t b) noexcept { return fp8_e4m3_t(static_cast<float>(a) + static_cast<float>(b)); }
inline fp8_e4m3_t operator-(fp8_e4m3_t a, fp8_e4m3_t b) noexcept { return fp8_e4m3_t(static_cast<float>(a) - static_cast<float>(b)); }
inline fp8_e4m3_t operator*(fp8_e4m3_t a, fp8_e4m3_t b) noexcept { return fp8_e4m3_t(static_cast<float>(a) * static_cast<float>(b)); }
inline fp8_e4m3_t operator/(fp8_e4m3_t a, fp8_e4m3_t b) noexcept { return fp8_e4m3_t(static_cast<float>(a) / static_cast<float>(b)); }
inline bool operator==(fp8_e4m3_t a, fp8_e4m3_t b) noexcept { return static_cast<float>(a) == static_cast<float>(b); }
inline bool operator!=(fp8_e4m3_t a, fp8_e4m3_t b) noexcept { return static_cast<float>(a) != static_cast<float>(b); }
inline bool operator<(fp8_e4m3_t a, fp8_e4m3_t b) noexcept { return static_cast<float>(a) < static_cast<float>(b); }
inline bool operator<=(fp8_e4m3_t a, fp8_e4m3_t b) noexcept { return static_cast<float>(a) <= static_cast<float>(b); }
inline bool operator>(fp8_e4m3_t a, fp8_e4m3_t b) noexcept { return static_cast<float>(a) > static_cast<float>(b); }
inline bool operator>=(fp8_e4m3_t a, fp8_e4m3_t b) noexcept { return static_cast<float>(a) >= static_cast<float>(b); }

// Microscaling FP8 E5M2 (1 sign, 5 exponent bias 15, 2 mantissa)
struct alignas(1) fp8_e5m2_t {
    uint8_t bits;
    fp8_e5m2_t() noexcept : bits(0) {}
    explicit fp8_e5m2_t(uint8_t b) noexcept : bits(b) {}

    explicit fp8_e5m2_t(float f) noexcept {
        uint32_t u;
        std::memcpy(&u, &f, sizeof(u));
        uint32_t sign = (u >> 24) & 0x80;
        int32_t exp = static_cast<int32_t>((u >> 23) & 0xFF) - 127 + 15;
        uint32_t mant = (u & 0x7FFFFF) >> 21;
        if (exp <= 0) {
            bits = static_cast<uint8_t>(sign);
        } else if (exp >= 31) {
            bits = static_cast<uint8_t>(sign | 0x7B);
        } else {
            bits = static_cast<uint8_t>(sign | (exp << 2) | (mant & 0x03));
        }
    }

    explicit fp8_e5m2_t(double d) noexcept : fp8_e5m2_t(static_cast<float>(d)) {}

    operator float() const noexcept {
        if ((bits & 0x7F) == 0) return (bits & 0x80) ? -0.0f : 0.0f;
        uint32_t sign = static_cast<uint32_t>(bits & 0x80) << 24;
        int32_t exp = static_cast<int32_t>((bits >> 2) & 0x1F);
        uint32_t mant = static_cast<uint32_t>(bits & 0x03);
        if (exp == 0) {
            float f = (mant / 4.0f) * std::ldexp(1.0f, -14);
            return (bits & 0x80) ? -f : f;
        }
        uint32_t u = sign | (static_cast<uint32_t>(exp - 15 + 127) << 23) | (mant << 21);
        float f;
        std::memcpy(&f, &u, sizeof(f));
        return f;
    }
};

inline fp8_e5m2_t operator+(fp8_e5m2_t a, fp8_e5m2_t b) noexcept { return fp8_e5m2_t(static_cast<float>(a) + static_cast<float>(b)); }
inline fp8_e5m2_t operator-(fp8_e5m2_t a, fp8_e5m2_t b) noexcept { return fp8_e5m2_t(static_cast<float>(a) - static_cast<float>(b)); }
inline fp8_e5m2_t operator*(fp8_e5m2_t a, fp8_e5m2_t b) noexcept { return fp8_e5m2_t(static_cast<float>(a) * static_cast<float>(b)); }
inline fp8_e5m2_t operator/(fp8_e5m2_t a, fp8_e5m2_t b) noexcept { return fp8_e5m2_t(static_cast<float>(a) / static_cast<float>(b)); }
inline bool operator==(fp8_e5m2_t a, fp8_e5m2_t b) noexcept { return static_cast<float>(a) == static_cast<float>(b); }
inline bool operator!=(fp8_e5m2_t a, fp8_e5m2_t b) noexcept { return static_cast<float>(a) != static_cast<float>(b); }
inline bool operator<(fp8_e5m2_t a, fp8_e5m2_t b) noexcept { return static_cast<float>(a) < static_cast<float>(b); }
inline bool operator<=(fp8_e5m2_t a, fp8_e5m2_t b) noexcept { return static_cast<float>(a) <= static_cast<float>(b); }
inline bool operator>(fp8_e5m2_t a, fp8_e5m2_t b) noexcept { return static_cast<float>(a) > static_cast<float>(b); }
inline bool operator>=(fp8_e5m2_t a, fp8_e5m2_t b) noexcept { return static_cast<float>(a) >= static_cast<float>(b); }

enum class DataType {
    Float32,
    Float64,
    Float16,
    BFloat16,
    FP8_E4M3,
    FP8_E5M2,
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Int4,
    Int1_58,
    Bool,
    String,
    Categorical,
    Timestamp,
    Vector,
    Decimal128
};

enum class DeviceType {
    CPU,
    Metal,
    CUDA,
    Auto,
    HeterogeneousSplit,
    HIP
};

inline size_t data_type_size(DataType type) {
    switch (type) {
        case DataType::Float32:     return sizeof(float);
        case DataType::Float64:     return sizeof(double);
        case DataType::Float16:     return 2;
        case DataType::BFloat16:    return sizeof(bf16_t);
        case DataType::FP8_E4M3:    return sizeof(fp8_e4m3_t);
        case DataType::FP8_E5M2:    return sizeof(fp8_e5m2_t);
        case DataType::Int8:        return sizeof(int8_t);
        case DataType::Int16:       return sizeof(int16_t);
        case DataType::Int32:       return sizeof(int32_t);
        case DataType::Int64:       return sizeof(int64_t);
        case DataType::UInt8:       return sizeof(uint8_t);
        case DataType::UInt16:      return sizeof(uint16_t);
        case DataType::UInt32:      return sizeof(uint32_t);
        case DataType::UInt64:      return sizeof(uint64_t);
        case DataType::Int4:        return 1; // packed storage byte
        case DataType::Int1_58:     return 1; // 2-bit packed (4 weights per byte)
        case DataType::Bool:        return sizeof(bool);
        case DataType::String:      return sizeof(int32_t); // offset index size
        case DataType::Categorical: return sizeof(int32_t); // category code size
        case DataType::Timestamp:   return sizeof(int64_t); // epoch nanoseconds
        case DataType::Vector:      return sizeof(float);   // element size
        case DataType::Decimal128:  return sizeof(__int128_t); // 16 bytes
    }
    return 0;
}

inline std::string data_type_name(DataType type) {
    switch (type) {
        case DataType::Float32:     return "float32";
        case DataType::Float64:     return "float64";
        case DataType::Float16:     return "float16";
        case DataType::BFloat16:    return "bfloat16";
        case DataType::FP8_E4M3:    return "fp8_e4m3";
        case DataType::FP8_E5M2:    return "fp8_e5m2";
        case DataType::Int8:        return "int8";
        case DataType::Int16:       return "int16";
        case DataType::Int32:       return "int32";
        case DataType::Int64:       return "int64";
        case DataType::UInt8:       return "uint8";
        case DataType::UInt16:      return "uint16";
        case DataType::UInt32:      return "uint32";
        case DataType::UInt64:      return "uint64";
        case DataType::Int4:        return "int4";
        case DataType::Int1_58:     return "int1_58";
        case DataType::Bool:        return "bool";
        case DataType::String:      return "string";
        case DataType::Categorical: return "categorical";
        case DataType::Timestamp:   return "timestamp[ns]";
        case DataType::Vector:      return "vector[float32]";
        case DataType::Decimal128:  return "decimal128";
    }
    return "unknown";
}

inline std::string device_type_name(DeviceType dev) {
    switch (dev) {
        case DeviceType::CPU:   return "CPU";
        case DeviceType::Metal: return "Metal";
        case DeviceType::CUDA:  return "CUDA";
        case DeviceType::HIP:   return "HIP";
        case DeviceType::Auto:  return "Auto";
        case DeviceType::HeterogeneousSplit: return "HeterogeneousSplit";
    }
    return "unknown";
}

} // namespace openkl
