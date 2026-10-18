#include "openkl/wasm/typed_array.hpp"
#include <sstream>
#include <stdexcept>

namespace openkl {
namespace wasm {

JSTypedArrayType JSTypedArrayBridge::get_js_type_for_dtype(DataType dtype) noexcept {
    switch (dtype) {
        case DataType::Float32: return JSTypedArrayType::Float32Array;
        case DataType::Float64: return JSTypedArrayType::Float64Array;
        case DataType::Int32:   return JSTypedArrayType::Int32Array;
        case DataType::UInt32:  return JSTypedArrayType::Uint32Array;
        case DataType::Int16:   return JSTypedArrayType::Int16Array;
        case DataType::UInt16:  return JSTypedArrayType::Uint16Array;
        case DataType::Int8:    return JSTypedArrayType::Int8Array;
        case DataType::UInt8:   return JSTypedArrayType::Uint8Array;
        case DataType::Int64:   return JSTypedArrayType::BigInt64Array;
        default:                return JSTypedArrayType::Unknown;
    }
}

std::string JSTypedArrayBridge::get_js_type_name(JSTypedArrayType type) noexcept {
    switch (type) {
        case JSTypedArrayType::Float32Array: return "Float32Array";
        case JSTypedArrayType::Float64Array: return "Float64Array";
        case JSTypedArrayType::Int32Array:   return "Int32Array";
        case JSTypedArrayType::Uint32Array:  return "Uint32Array";
        case JSTypedArrayType::Int16Array:   return "Int16Array";
        case JSTypedArrayType::Uint16Array:  return "Uint16Array";
        case JSTypedArrayType::Int8Array:    return "Int8Array";
        case JSTypedArrayType::Uint8Array:   return "Uint8Array";
        case JSTypedArrayType::BigInt64Array:return "BigInt64Array";
        default:                             return "Uint8Array";
    }
}

DataType JSTypedArrayBridge::get_dtype_for_js_type(const std::string& type_name) noexcept {
    if (type_name == "Float32Array") return DataType::Float32;
    if (type_name == "Float64Array") return DataType::Float64;
    if (type_name == "Int32Array")   return DataType::Int32;
    if (type_name == "Uint32Array")  return DataType::UInt32;
    if (type_name == "Int16Array")   return DataType::Int16;
    if (type_name == "Uint16Array")  return DataType::UInt16;
    if (type_name == "Int8Array")    return DataType::Int8;
    if (type_name == "Uint8Array")   return DataType::UInt8;
    if (type_name == "BigInt64Array")return DataType::Int64;
    return DataType::UInt8;
}

JSTypedArrayDescriptor JSTypedArrayBridge::create_view(const NDArray& array) {
    if (!array.is_c_contiguous()) {
        throw std::runtime_error("JavaScript TypedArray views require C-contiguous memory layout");
    }

    JSTypedArrayType js_type = get_js_type_for_dtype(array.dtype());
    std::string name = get_js_type_name(js_type);

    JSTypedArrayDescriptor desc;
    desc.type = js_type;
    desc.type_name = name;
    desc.data_ptr = array.raw_data();
    desc.mutable_data_ptr = const_cast<void*>(array.raw_data());
    desc.byte_offset = reinterpret_cast<uintptr_t>(array.raw_data());
    desc.length = array.size();
    desc.byte_length = array.nbytes();
    desc.bytes_per_element = array.itemsize();
    return desc;
}

std::shared_ptr<NDArray> JSTypedArrayBridge::from_view(const JSTypedArrayDescriptor& desc,
                                                      const std::vector<int64_t>& shape) {
    DataType dt = get_dtype_for_js_type(desc.type_name);
    // Wrap without copying (device = CPU / Wasm memory)
    return NDArray::from_raw_data(desc.data_ptr, shape, dt, DeviceType::CPU, /*copy=*/false);
}

std::string JSTypedArrayBridge::generate_js_instantiation(const JSTypedArrayDescriptor& desc,
                                                         const std::string& buffer_name) {
    std::ostringstream oss;
    oss << "new " << desc.type_name << "(" << buffer_name << ", "
        << desc.byte_offset << ", " << desc.length << ")";
    return oss.str();
}

} // namespace wasm
} // namespace openkl
