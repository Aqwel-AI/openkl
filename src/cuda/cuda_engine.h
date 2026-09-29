#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace openkl {
namespace cuda {

bool is_available();
std::string get_device_name();

void* allocate_managed(size_t bytes);
void free_managed(void* ptr);

// Reductions
double sum_float(const void* data, size_t count);
double sum_double(const void* data, size_t count);
double sum_int32(const void* data, size_t count);
double sum_int64(const void* data, size_t count);

double min_float(const void* data, size_t count);
double max_float(const void* data, size_t count);

// Binary arithmetic
void add_float(const void* a, const void* b, void* out, size_t count);
void subtract_float(const void* a, const void* b, void* out, size_t count);
void multiply_float(const void* a, const void* b, void* out, size_t count);
void divide_float(const void* a, const void* b, void* out, size_t count);
void modulo_float(const void* a, const void* b, void* out, size_t count);
void power_float(const void* a, const void* b, void* out, size_t count);

// Scalar arithmetic
void add_scalar_float(const void* a, float scalar, void* out, size_t count);
void subtract_scalar_float(const void* a, float scalar, void* out, size_t count);
void rsubtract_scalar_float(const void* a, float scalar, void* out, size_t count);
void multiply_scalar_float(const void* a, float scalar, void* out, size_t count);
void divide_scalar_float(const void* a, float scalar, void* out, size_t count);
void rdivide_scalar_float(const void* a, float scalar, void* out, size_t count);
void modulo_scalar_float(const void* a, float scalar, void* out, size_t count);
void power_scalar_float(const void* a, float scalar, void* out, size_t count);
void rpower_scalar_float(const void* a, float scalar, void* out, size_t count);

// Unary math
void abs_float(const void* a, void* out, size_t count);
void sqrt_float(const void* a, void* out, size_t count);
void exp_float(const void* a, void* out, size_t count);
void log_float(const void* a, void* out, size_t count);

// Comparisons (Scalar & Binary)
void greater_than_float(const void* a, float threshold, void* out_mask, size_t count);
void greater_equal_float(const void* a, float threshold, void* out_mask, size_t count);
void less_than_float(const void* a, float threshold, void* out_mask, size_t count);
void less_equal_float(const void* a, float threshold, void* out_mask, size_t count);
void equal_float(const void* a, float threshold, void* out_mask, size_t count);
void not_equal_float(const void* a, float threshold, void* out_mask, size_t count);

void greater_than_binary_float(const void* a, const void* b, void* out_mask, size_t count);
void greater_equal_binary_float(const void* a, const void* b, void* out_mask, size_t count);
void less_than_binary_float(const void* a, const void* b, void* out_mask, size_t count);
void less_equal_binary_float(const void* a, const void* b, void* out_mask, size_t count);
void equal_binary_float(const void* a, const void* b, void* out_mask, size_t count);
void not_equal_binary_float(const void* a, const void* b, void* out_mask, size_t count);

// Boolean & Bitwise
void bitwise_and_u8(const void* a, const void* b, void* out, size_t count);
void bitwise_or_u8(const void* a, const void* b, void* out, size_t count);
void bitwise_xor_u8(const void* a, const void* b, void* out, size_t count);
void bitwise_not_u8(const void* a, void* out, size_t count);

} // namespace cuda
} // namespace openkl
