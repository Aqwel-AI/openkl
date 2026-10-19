#include "openkl/quant/gemv.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <algorithm>
#include <thread>
#include <vector>

namespace openkl {
namespace quant {

// ============================================================================
// Phase 274: Packing & Unpacking Routines
// ============================================================================

static inline uint8_t read_byte_as_uint8(const NDArray& arr, const void* ptr, int64_t idx) {
    if (arr.dtype() == DataType::Int8) {
        return static_cast<uint8_t>(static_cast<const int8_t*>(ptr)[idx]);
    } else if (arr.dtype() == DataType::UInt8) {
        return static_cast<const uint8_t*>(ptr)[idx];
    } else if (arr.dtype() == DataType::Int32) {
        return static_cast<uint8_t>(static_cast<const int32_t*>(ptr)[idx]);
    } else {
        return static_cast<uint8_t>(std::round(static_cast<const float*>(ptr)[idx]));
    }
}

std::shared_ptr<NDArray> pack_int4(const NDArray& int_tensor) {
    if (int_tensor.ndim() != 2) {
        throw std::invalid_argument("pack_int4 expects 2D tensor [M, K]");
    }
    int64_t M = int_tensor.shape()[0];
    int64_t K = int_tensor.shape()[1];
    if (K % 2 != 0) {
        throw std::invalid_argument("pack_int4: K must be divisible by 2");
    }
    int64_t packed_K = K / 2;
    auto packed = NDArray::create({M, packed_K}, DataType::UInt8);
    const void* in_raw = int_tensor.raw_data();
    uint8_t* out_ptr = static_cast<uint8_t*>(packed->raw_data());

    if (int_tensor.dtype() == DataType::Int8) {
        const int8_t* in_ptr = static_cast<const int8_t*>(in_raw);
        for (int64_t m = 0; m < M; ++m) {
            const int8_t* row_in = in_ptr + m * K;
            uint8_t* row_out = out_ptr + m * packed_K;
            #pragma clang loop vectorize(enable)
            for (int64_t k = 0; k < packed_K; ++k) {
                uint8_t low = static_cast<uint8_t>(row_in[2 * k]) & 0x0F;
                uint8_t high = static_cast<uint8_t>(row_in[2 * k + 1]) & 0x0F;
                row_out[k] = low | (high << 4);
            }
        }
    } else {
        for (int64_t m = 0; m < M; ++m) {
            uint8_t* row_out = out_ptr + m * packed_K;
            for (int64_t k = 0; k < packed_K; ++k) {
                uint8_t low = read_byte_as_uint8(int_tensor, in_raw, m * K + 2 * k) & 0x0F;
                uint8_t high = read_byte_as_uint8(int_tensor, in_raw, m * K + 2 * k + 1) & 0x0F;
                row_out[k] = low | (high << 4);
            }
        }
    }
    return packed;
}

std::shared_ptr<NDArray> unpack_int4(const NDArray& packed_tensor, int64_t original_k) {
    if (packed_tensor.ndim() != 2) {
        throw std::invalid_argument("unpack_int4 expects 2D packed tensor [M, packed_K]");
    }
    int64_t M = packed_tensor.shape()[0];
    int64_t packed_K = packed_tensor.shape()[1];
    if (original_k != packed_K * 2) {
        throw std::invalid_argument("unpack_int4: original_k must equal packed_K * 2");
    }
    auto unpacked = NDArray::create({M, original_k}, DataType::Int8);
    const uint8_t* in_ptr = static_cast<const uint8_t*>(packed_tensor.raw_data());
    int8_t* out_ptr = static_cast<int8_t*>(unpacked->raw_data());

    for (int64_t m = 0; m < M; ++m) {
        const uint8_t* row_in = in_ptr + m * packed_K;
        int8_t* row_out = out_ptr + m * original_k;
        #pragma clang loop vectorize(enable)
        for (int64_t k = 0; k < packed_K; ++k) {
            uint8_t b = row_in[k];
            row_out[2 * k] = static_cast<int8_t>(b & 0x0F);
            row_out[2 * k + 1] = static_cast<int8_t>((b >> 4) & 0x0F);
        }
    }
    return unpacked;
}

std::shared_ptr<NDArray> pack_int2(const NDArray& int_tensor) {
    if (int_tensor.ndim() != 2) {
        throw std::invalid_argument("pack_int2 expects 2D tensor [M, K]");
    }
    int64_t M = int_tensor.shape()[0];
    int64_t K = int_tensor.shape()[1];
    if (K % 4 != 0) {
        throw std::invalid_argument("pack_int2: K must be divisible by 4");
    }
    int64_t packed_K = K / 4;
    auto packed = NDArray::create({M, packed_K}, DataType::UInt8);
    const void* in_raw = int_tensor.raw_data();
    uint8_t* out_ptr = static_cast<uint8_t*>(packed->raw_data());

    if (int_tensor.dtype() == DataType::Int8) {
        const int8_t* in_ptr = static_cast<const int8_t*>(in_raw);
        for (int64_t m = 0; m < M; ++m) {
            const int8_t* row_in = in_ptr + m * K;
            uint8_t* row_out = out_ptr + m * packed_K;
            #pragma clang loop vectorize(enable)
            for (int64_t k = 0; k < packed_K; ++k) {
                uint8_t v0 = static_cast<uint8_t>(row_in[4 * k]) & 0x03;
                uint8_t v1 = static_cast<uint8_t>(row_in[4 * k + 1]) & 0x03;
                uint8_t v2 = static_cast<uint8_t>(row_in[4 * k + 2]) & 0x03;
                uint8_t v3 = static_cast<uint8_t>(row_in[4 * k + 3]) & 0x03;
                row_out[k] = v0 | (v1 << 2) | (v2 << 4) | (v3 << 6);
            }
        }
    } else {
        for (int64_t m = 0; m < M; ++m) {
            uint8_t* row_out = out_ptr + m * packed_K;
            for (int64_t k = 0; k < packed_K; ++k) {
                uint8_t v0 = read_byte_as_uint8(int_tensor, in_raw, m * K + 4 * k) & 0x03;
                uint8_t v1 = read_byte_as_uint8(int_tensor, in_raw, m * K + 4 * k + 1) & 0x03;
                uint8_t v2 = read_byte_as_uint8(int_tensor, in_raw, m * K + 4 * k + 2) & 0x03;
                uint8_t v3 = read_byte_as_uint8(int_tensor, in_raw, m * K + 4 * k + 3) & 0x03;
                row_out[k] = v0 | (v1 << 2) | (v2 << 4) | (v3 << 6);
            }
        }
    }
    return packed;
}

std::shared_ptr<NDArray> unpack_int2(const NDArray& packed_tensor, int64_t original_k) {
    if (packed_tensor.ndim() != 2) {
        throw std::invalid_argument("unpack_int2 expects 2D packed tensor [M, packed_K]");
    }
    int64_t M = packed_tensor.shape()[0];
    int64_t packed_K = packed_tensor.shape()[1];
    if (original_k != packed_K * 4) {
        throw std::invalid_argument("unpack_int2: original_k must equal packed_K * 4");
    }
    auto unpacked = NDArray::create({M, original_k}, DataType::Int8);
    const uint8_t* in_ptr = static_cast<const uint8_t*>(packed_tensor.raw_data());
    int8_t* out_ptr = static_cast<int8_t*>(unpacked->raw_data());

    for (int64_t m = 0; m < M; ++m) {
        const uint8_t* row_in = in_ptr + m * packed_K;
        int8_t* row_out = out_ptr + m * original_k;
        #pragma clang loop vectorize(enable)
        for (int64_t k = 0; k < packed_K; ++k) {
            uint8_t b = row_in[k];
            row_out[4 * k] = static_cast<int8_t>(b & 0x03);
            row_out[4 * k + 1] = static_cast<int8_t>((b >> 2) & 0x03);
            row_out[4 * k + 2] = static_cast<int8_t>((b >> 4) & 0x03);
            row_out[4 * k + 3] = static_cast<int8_t>((b >> 6) & 0x03);
        }
    }
    return unpacked;
}

std::shared_ptr<NDArray> pack_int3(const NDArray& int_tensor) {
    if (int_tensor.ndim() != 2) {
        throw std::invalid_argument("pack_int3 expects 2D tensor [M, K]");
    }
    int64_t M = int_tensor.shape()[0];
    int64_t K = int_tensor.shape()[1];
    if (K % 8 != 0) {
        throw std::invalid_argument("pack_int3: K must be divisible by 8");
    }
    int64_t packed_K = (K * 3) / 8;
    auto packed = NDArray::create({M, packed_K}, DataType::UInt8);
    const void* in_raw = int_tensor.raw_data();
    uint8_t* out_ptr = static_cast<uint8_t*>(packed->raw_data());

    if (int_tensor.dtype() == DataType::Int8) {
        const int8_t* in_ptr = static_cast<const int8_t*>(in_raw);
        for (int64_t m = 0; m < M; ++m) {
            const int8_t* row_in = in_ptr + m * K;
            uint8_t* row_out = out_ptr + m * packed_K;
            for (int64_t k = 0; k < K / 8; ++k) {
                uint32_t v0 = static_cast<uint32_t>(row_in[8 * k]) & 7;
                uint32_t v1 = static_cast<uint32_t>(row_in[8 * k + 1]) & 7;
                uint32_t v2 = static_cast<uint32_t>(row_in[8 * k + 2]) & 7;
                uint32_t v3 = static_cast<uint32_t>(row_in[8 * k + 3]) & 7;
                uint32_t v4 = static_cast<uint32_t>(row_in[8 * k + 4]) & 7;
                uint32_t v5 = static_cast<uint32_t>(row_in[8 * k + 5]) & 7;
                uint32_t v6 = static_cast<uint32_t>(row_in[8 * k + 6]) & 7;
                uint32_t v7 = static_cast<uint32_t>(row_in[8 * k + 7]) & 7;

                uint32_t packed24 = v0 | (v1 << 3) | (v2 << 6) | (v3 << 9) |
                                    (v4 << 12) | (v5 << 15) | (v6 << 18) | (v7 << 21);

                row_out[3 * k] = static_cast<uint8_t>(packed24 & 0xFF);
                row_out[3 * k + 1] = static_cast<uint8_t>((packed24 >> 8) & 0xFF);
                row_out[3 * k + 2] = static_cast<uint8_t>((packed24 >> 16) & 0xFF);
            }
        }
    } else {
        for (int64_t m = 0; m < M; ++m) {
            uint8_t* row_out = out_ptr + m * packed_K;
            for (int64_t k = 0; k < K / 8; ++k) {
                uint32_t v0 = read_byte_as_uint8(int_tensor, in_raw, m * K + 8 * k) & 7;
                uint32_t v1 = read_byte_as_uint8(int_tensor, in_raw, m * K + 8 * k + 1) & 7;
                uint32_t v2 = read_byte_as_uint8(int_tensor, in_raw, m * K + 8 * k + 2) & 7;
                uint32_t v3 = read_byte_as_uint8(int_tensor, in_raw, m * K + 8 * k + 3) & 7;
                uint32_t v4 = read_byte_as_uint8(int_tensor, in_raw, m * K + 8 * k + 4) & 7;
                uint32_t v5 = read_byte_as_uint8(int_tensor, in_raw, m * K + 8 * k + 5) & 7;
                uint32_t v6 = read_byte_as_uint8(int_tensor, in_raw, m * K + 8 * k + 6) & 7;
                uint32_t v7 = read_byte_as_uint8(int_tensor, in_raw, m * K + 8 * k + 7) & 7;

                uint32_t packed24 = v0 | (v1 << 3) | (v2 << 6) | (v3 << 9) |
                                    (v4 << 12) | (v5 << 15) | (v6 << 18) | (v7 << 21);

                row_out[3 * k] = static_cast<uint8_t>(packed24 & 0xFF);
                row_out[3 * k + 1] = static_cast<uint8_t>((packed24 >> 8) & 0xFF);
                row_out[3 * k + 2] = static_cast<uint8_t>((packed24 >> 16) & 0xFF);
            }
        }
    }
    return packed;
}

std::shared_ptr<NDArray> unpack_int3(const NDArray& packed_tensor, int64_t original_k) {
    if (packed_tensor.ndim() != 2) {
        throw std::invalid_argument("unpack_int3 expects 2D packed tensor [M, packed_K]");
    }
    int64_t M = packed_tensor.shape()[0];
    int64_t packed_K = packed_tensor.shape()[1];
    if (original_k != (packed_K * 8) / 3) {
        throw std::invalid_argument("unpack_int3: original_k mismatch with packed_K");
    }
    auto unpacked = NDArray::create({M, original_k}, DataType::Int8);
    const uint8_t* in_ptr = static_cast<const uint8_t*>(packed_tensor.raw_data());
    int8_t* out_ptr = static_cast<int8_t*>(unpacked->raw_data());

    for (int64_t m = 0; m < M; ++m) {
        const uint8_t* row_in = in_ptr + m * packed_K;
        int8_t* row_out = out_ptr + m * original_k;
        for (int64_t k = 0; k < original_k / 8; ++k) {
            uint32_t b0 = row_in[3 * k];
            uint32_t b1 = row_in[3 * k + 1];
            uint32_t b2 = row_in[3 * k + 2];
            uint32_t packed24 = b0 | (b1 << 8) | (b2 << 16);

            row_out[8 * k] = static_cast<int8_t>(packed24 & 7);
            row_out[8 * k + 1] = static_cast<int8_t>((packed24 >> 3) & 7);
            row_out[8 * k + 2] = static_cast<int8_t>((packed24 >> 6) & 7);
            row_out[8 * k + 3] = static_cast<int8_t>((packed24 >> 9) & 7);
            row_out[8 * k + 4] = static_cast<int8_t>((packed24 >> 12) & 7);
            row_out[8 * k + 5] = static_cast<int8_t>((packed24 >> 15) & 7);
            row_out[8 * k + 6] = static_cast<int8_t>((packed24 >> 18) & 7);
            row_out[8 * k + 7] = static_cast<int8_t>((packed24 >> 21) & 7);
        }
    }
    return unpacked;
}

// ============================================================================
// Phase 274: Fused Low-Bit GEMV Micro-Kernels
// ============================================================================

std::shared_ptr<NDArray> gemv_int4(const NDArray& x,
                                   const NDArray& packed_w,
                                   const NDArray& scales,
                                   const NDArray* zeros,
                                   int group_size,
                                   const NDArray* bias) {
    // x: [1, K] or [K]
    // packed_w: [M, K / 2]
    // scales: [M, num_groups]
    // zeros: [M, num_groups] (optional)
    int64_t K = x.size();
    if (packed_w.ndim() != 2) {
        throw std::invalid_argument("gemv_int4: packed_w must be 2D [M, K/2]");
    }
    int64_t M = packed_w.shape()[0];
    int64_t packed_K = packed_w.shape()[1];
    if (packed_K * 2 != K) {
        throw std::invalid_argument("gemv_int4: packed_w dimensions incompatible with vector x length");
    }
    int64_t num_groups = (K + group_size - 1) / group_size;

    auto y = NDArray::create({M}, DataType::Float32);
    const float* x_ptr = static_cast<const float*>(x.raw_data());
    const uint8_t* w_ptr = static_cast<const uint8_t*>(packed_w.raw_data());
    const float* s_ptr = static_cast<const float*>(scales.raw_data());
    const float* z_ptr = zeros ? static_cast<const float*>(zeros->raw_data()) : nullptr;
    const float* b_ptr = bias ? static_cast<const float*>(bias->raw_data()) : nullptr;
    float* y_ptr = static_cast<float*>(y->raw_data());

    // Parallelize over M output channels
    unsigned int n_threads = std::min(8u, std::max(1u, std::thread::hardware_concurrency()));
    int64_t chunk = (M + n_threads - 1) / n_threads;

    auto worker = [&](int64_t m_start, int64_t m_end) {
        for (int64_t m = m_start; m < m_end; ++m) {
            float acc = b_ptr ? b_ptr[m] : 0.0f;
            const uint8_t* row_w = w_ptr + m * packed_K;
            const float* row_s = s_ptr + m * num_groups;
            const float* row_z = z_ptr ? (z_ptr + m * num_groups) : nullptr;

            for (int64_t g = 0; g < num_groups; ++g) {
                float scale = row_s[g];
                float zero = row_z ? row_z[g] : 0.0f;
                int64_t k_start = g * group_size;
                int64_t k_end = std::min(K, (g + 1) * group_size);
                int64_t byte_start = k_start / 2;
                int64_t byte_end = k_end / 2;

                float group_acc = 0.0f;
                #pragma clang loop vectorize(enable)
                for (int64_t b = byte_start; b < byte_end; ++b) {
                    uint8_t byte_val = row_w[b];
                    float q0 = static_cast<float>(byte_val & 0x0F);
                    float q1 = static_cast<float>((byte_val >> 4) & 0x0F);
                    float w0 = (q0 - zero) * scale;
                    float w1 = (q1 - zero) * scale;
                    group_acc += x_ptr[2 * b] * w0 + x_ptr[2 * b + 1] * w1;
                }
                acc += group_acc;
            }
            y_ptr[m] = acc;
        }
    };

    std::vector<std::thread> threads;
    for (unsigned int t = 0; t < n_threads; ++t) {
        int64_t m_start = t * chunk;
        int64_t m_end = std::min(M, m_start + chunk);
        if (m_start < m_end) {
            threads.emplace_back(worker, m_start, m_end);
        }
    }
    for (auto& th : threads) {
        th.join();
    }

    return y;
}

std::shared_ptr<NDArray> gemv_int2(const NDArray& x,
                                   const NDArray& packed_w,
                                   const NDArray& scales,
                                   const NDArray* zeros,
                                   int group_size,
                                   const NDArray* bias) {
    int64_t K = x.size();
    int64_t M = packed_w.shape()[0];
    int64_t packed_K = packed_w.shape()[1];
    if (packed_K * 4 != K) {
        throw std::invalid_argument("gemv_int2: packed_w dimensions incompatible with vector x length");
    }
    int64_t num_groups = (K + group_size - 1) / group_size;

    auto y = NDArray::create({M}, DataType::Float32);
    const float* x_ptr = static_cast<const float*>(x.raw_data());
    const uint8_t* w_ptr = static_cast<const uint8_t*>(packed_w.raw_data());
    const float* s_ptr = static_cast<const float*>(scales.raw_data());
    const float* z_ptr = zeros ? static_cast<const float*>(zeros->raw_data()) : nullptr;
    const float* b_ptr = bias ? static_cast<const float*>(bias->raw_data()) : nullptr;
    float* y_ptr = static_cast<float*>(y->raw_data());

    for (int64_t m = 0; m < M; ++m) {
        float acc = b_ptr ? b_ptr[m] : 0.0f;
        const uint8_t* row_w = w_ptr + m * packed_K;
        const float* row_s = s_ptr + m * num_groups;
        const float* row_z = z_ptr ? (z_ptr + m * num_groups) : nullptr;

        for (int64_t g = 0; g < num_groups; ++g) {
            float scale = row_s[g];
            float zero = row_z ? row_z[g] : 0.0f;
            int64_t k_start = g * group_size;
            int64_t k_end = std::min(K, (g + 1) * group_size);
            int64_t byte_start = k_start / 4;
            int64_t byte_end = k_end / 4;

            float group_acc = 0.0f;
            #pragma clang loop vectorize(enable)
            for (int64_t b = byte_start; b < byte_end; ++b) {
                uint8_t byte_val = row_w[b];
                float q0 = static_cast<float>(byte_val & 0x03);
                float q1 = static_cast<float>((byte_val >> 2) & 0x03);
                float q2 = static_cast<float>((byte_val >> 4) & 0x03);
                float q3 = static_cast<float>((byte_val >> 6) & 0x03);

                group_acc += x_ptr[4 * b] * ((q0 - zero) * scale) +
                             x_ptr[4 * b + 1] * ((q1 - zero) * scale) +
                             x_ptr[4 * b + 2] * ((q2 - zero) * scale) +
                             x_ptr[4 * b + 3] * ((q3 - zero) * scale);
            }
            acc += group_acc;
        }
        y_ptr[m] = acc;
    }
    return y;
}

std::shared_ptr<NDArray> gemv_int3(const NDArray& x,
                                   const NDArray& packed_w,
                                   const NDArray& scales,
                                   const NDArray* zeros,
                                   int group_size,
                                   const NDArray* bias) {
    int64_t K = x.size();
    int64_t M = packed_w.shape()[0];
    int64_t num_groups = (K + group_size - 1) / group_size;

    auto y = NDArray::create({M}, DataType::Float32);
    const float* x_ptr = static_cast<const float*>(x.raw_data());
    const uint8_t* w_ptr = static_cast<const uint8_t*>(packed_w.raw_data());
    const float* s_ptr = static_cast<const float*>(scales.raw_data());
    const float* z_ptr = zeros ? static_cast<const float*>(zeros->raw_data()) : nullptr;
    const float* b_ptr = bias ? static_cast<const float*>(bias->raw_data()) : nullptr;
    float* y_ptr = static_cast<float*>(y->raw_data());

    int64_t packed_row_bytes = (K * 3) / 8;

    for (int64_t m = 0; m < M; ++m) {
        float acc = b_ptr ? b_ptr[m] : 0.0f;
        const uint8_t* row_w = w_ptr + m * packed_row_bytes;
        const float* row_s = s_ptr + m * num_groups;
        const float* row_z = z_ptr ? (z_ptr + m * num_groups) : nullptr;

        for (int64_t g = 0; g < num_groups; ++g) {
            float scale = row_s[g];
            float zero = row_z ? row_z[g] : 0.0f;
            int64_t k_start = g * group_size;
            int64_t k_end = std::min(K, (g + 1) * group_size);
            int64_t octet_start = k_start / 8;
            int64_t octet_end = k_end / 8;

            float group_acc = 0.0f;
            for (int64_t oct = octet_start; oct < octet_end; ++oct) {
                uint32_t b0 = row_w[3 * oct];
                uint32_t b1 = row_w[3 * oct + 1];
                uint32_t b2 = row_w[3 * oct + 2];
                uint32_t p = b0 | (b1 << 8) | (b2 << 16);

                for (int i = 0; i < 8; ++i) {
                    float q = static_cast<float>((p >> (3 * i)) & 7);
                    group_acc += x_ptr[8 * oct + i] * ((q - zero) * scale);
                }
            }
            acc += group_acc;
        }
        y_ptr[m] = acc;
    }
    return y;
}

std::shared_ptr<NDArray> gemv_lowbit(const NDArray& x,
                                     const NDArray& packed_w,
                                     const NDArray& scales,
                                     const NDArray* zeros,
                                     int bits,
                                     int group_size,
                                     const NDArray* bias) {
    if (bits == 4) {
        return gemv_int4(x, packed_w, scales, zeros, group_size, bias);
    } else if (bits == 2) {
        return gemv_int2(x, packed_w, scales, zeros, group_size, bias);
    } else if (bits == 3) {
        return gemv_int3(x, packed_w, scales, zeros, group_size, bias);
    }
    throw std::invalid_argument("gemv_lowbit: supported bitwidths are 2, 3, and 4");
}

} // namespace quant
} // namespace openkl
