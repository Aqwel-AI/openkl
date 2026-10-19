#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include "openkl/compute/ndarray.hpp"

namespace openkl {
namespace quant {

// ============================================================================
// Phase 274: Fused Low-Bit GEMV Micro-Kernels (INT4 / INT3 / INT2)
// ============================================================================

// Pack floating point weights into packed INT4 nibbles:
// 2 values per byte (low nibble, high nibble)
std::shared_ptr<NDArray> pack_int4(const NDArray& int_tensor);

// Unpack INT4 nibbles into uint8 / float tensor
std::shared_ptr<NDArray> unpack_int4(const NDArray& packed_tensor, int64_t original_k);

// Pack floating point weights into packed INT2 values:
// 4 values per byte
std::shared_ptr<NDArray> pack_int2(const NDArray& int_tensor);

// Unpack INT2 values into uint8 / float tensor
std::shared_ptr<NDArray> unpack_int2(const NDArray& packed_tensor, int64_t original_k);

// Pack floating point weights into packed INT3 values:
// 8 3-bit values packed into 3 bytes (24 bits)
std::shared_ptr<NDArray> pack_int3(const NDArray& int_tensor);

// Unpack INT3 values into uint8 / float tensor
std::shared_ptr<NDArray> unpack_int3(const NDArray& packed_tensor, int64_t original_k);

// Fused multi-threaded INT4 GEMV micro-kernel:
// y = x * W_int4^T + bias
// x: [1, K] or [K]
// packed_w: [M, K / 2]
// scales: [M, K / group_size]
// zeros: [M, K / group_size] (optional, defaults to zero)
// bias: [M] (optional)
std::shared_ptr<NDArray> gemv_int4(const NDArray& x,
                                   const NDArray& packed_w,
                                   const NDArray& scales,
                                   const NDArray* zeros = nullptr,
                                   int group_size = 128,
                                   const NDArray* bias = nullptr);

// Fused multi-threaded INT3 GEMV micro-kernel:
std::shared_ptr<NDArray> gemv_int3(const NDArray& x,
                                   const NDArray& packed_w,
                                   const NDArray& scales,
                                   const NDArray* zeros = nullptr,
                                   int group_size = 128,
                                   const NDArray* bias = nullptr);

// Fused multi-threaded INT2 GEMV micro-kernel:
std::shared_ptr<NDArray> gemv_int2(const NDArray& x,
                                   const NDArray& packed_w,
                                   const NDArray& scales,
                                   const NDArray* zeros = nullptr,
                                   int group_size = 128,
                                   const NDArray* bias = nullptr);

// Universal Low-Bit GEMV dispatcher:
std::shared_ptr<NDArray> gemv_lowbit(const NDArray& x,
                                     const NDArray& packed_w,
                                     const NDArray& scales,
                                     const NDArray* zeros = nullptr,
                                     int bits = 4,
                                     int group_size = 128,
                                     const NDArray* bias = nullptr);

} // namespace quant
} // namespace openkl
