#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace openkl {
namespace metal {

bool is_available();
std::string get_device_name();

void* allocate_buffer(size_t bytes, void** out_native_handle);
void free_buffer(void* native_handle);

// Compute kernels
double sum_float(const void* data, size_t count, void* mtl_buf_handle = nullptr);
double sum_double(const void* data, size_t count, void* mtl_buf_handle = nullptr);
double sum_int32(const void* data, size_t count, void* mtl_buf_handle = nullptr);
double sum_int64(const void* data, size_t count, void* mtl_buf_handle = nullptr);

void add_float(const void* a, const void* b, void* out, size_t count,
               void* handle_a = nullptr, void* handle_b = nullptr, void* handle_out = nullptr);

void add_scalar_float(const void* a, float scalar, void* out, size_t count,
                      void* handle_a = nullptr, void* handle_out = nullptr);

void greater_than_float(const void* a, float threshold, void* out_mask, size_t count,
                        void* handle_a = nullptr, void* handle_out = nullptr);

} // namespace metal
} // namespace openkl
