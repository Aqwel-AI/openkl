#pragma once

#include <cstdint>
#include <string>
#include <stdexcept>

namespace openkl {

#if defined(__FLT16_MANT_DIG__) || defined(__ARM_FP16_FORMAT_IEEE) || (defined(__clang__) && defined(__aarch64__))
typedef _Float16 fp16_t;
#define OPENKL_HAS_NATIVE_FP16 1
#else
typedef uint16_t fp16_t;
#define OPENKL_HAS_NATIVE_FP16 0
#endif

enum class DataType {
    Float32,
    Float64,
    Float16,
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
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
    Auto
};

inline size_t data_type_size(DataType type) {
    switch (type) {
        case DataType::Float32:     return sizeof(float);
        case DataType::Float64:     return sizeof(double);
        case DataType::Float16:     return 2;
        case DataType::Int8:        return sizeof(int8_t);
        case DataType::Int16:       return sizeof(int16_t);
        case DataType::Int32:       return sizeof(int32_t);
        case DataType::Int64:       return sizeof(int64_t);
        case DataType::UInt8:       return sizeof(uint8_t);
        case DataType::UInt16:      return sizeof(uint16_t);
        case DataType::UInt32:      return sizeof(uint32_t);
        case DataType::UInt64:      return sizeof(uint64_t);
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
        case DataType::Int8:        return "int8";
        case DataType::Int16:       return "int16";
        case DataType::Int32:       return "int32";
        case DataType::Int64:       return "int64";
        case DataType::UInt8:       return "uint8";
        case DataType::UInt16:      return "uint16";
        case DataType::UInt32:      return "uint32";
        case DataType::UInt64:      return "uint64";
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
        case DeviceType::Auto:  return "Auto";
    }
    return "unknown";
}

} // namespace openkl
