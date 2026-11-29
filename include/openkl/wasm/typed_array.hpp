#pragma once

#include "openkl/compute/ndarray.hpp"
#include <string>
#include <vector>
#include <cstdint>
#include <cstddef>
#include <memory>

namespace openkl {
namespace wasm {

enum class JSTypedArrayType {
    Float32Array,
    Float64Array,
    Int32Array,
    Uint32Array,
    Int16Array,
    Uint16Array,
    Int8Array,
    Uint8Array,
    BigInt64Array,
    Unknown
};

struct JSTypedArrayDescriptor {
    JSTypedArrayType type;
    std::string type_name;
    uintptr_t byte_offset;
    size_t length;
    size_t byte_length;
    size_t bytes_per_element;
    const void* data_ptr;
    void* mutable_data_ptr;
};

class JSTypedArrayBridge {
public:
    static JSTypedArrayType get_js_type_for_dtype(DataType dtype) noexcept;
    static std::string get_js_type_name(JSTypedArrayType type) noexcept;
    static DataType get_dtype_for_js_type(const std::string& type_name) noexcept;

    // Zero-copy TypedArray descriptor creation from OpenKL NDArray
    static JSTypedArrayDescriptor create_view(const NDArray& array);

    // Reconstruct OpenKL NDArray wrapping JavaScript TypedArray memory
    static std::shared_ptr<NDArray> from_view(const JSTypedArrayDescriptor& desc,
                                              const std::vector<int64_t>& shape);

    // Generate JavaScript code snippet to construct the zero-copy TypedArray view
    static std::string generate_js_instantiation(const JSTypedArrayDescriptor& desc,
                                                 const std::string& buffer_name = "wasmMemory.buffer");
};

} // namespace wasm
} // namespace openkl
