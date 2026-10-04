#pragma once

#include <cstdint>
#include <string>
#include <stdexcept>

namespace openkl {

enum class DataType {
    Float32,
    Float64,
    Int32,
    Int64,
    UInt8,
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
        case DataType::Int32:       return sizeof(int32_t);
        case DataType::Int64:       return sizeof(int64_t);
        case DataType::UInt8:       return sizeof(uint8_t);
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
        case DataType::Int32:       return "int32";
        case DataType::Int64:       return "int64";
        case DataType::UInt8:       return "uint8";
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
