#pragma once

#include "openkl/core/types.hpp"
#include "openkl/compute/ndarray.hpp"
#include <vector>
#include <memory>
#include <cstdint>
#include <string>
#include <utility>

namespace openkl {
namespace kernels {

struct BitNetStats {
    uint64_t total_gemm_calls = 0;
    uint64_t total_flops_eliminated = 0; // Number of multiplications replaced by additions
    double total_time_ms = 0.0;
    double avg_latency_us = 0.0;
    double speedup_vs_fp16 = 0.0;
};

/**
 * 1.58-bit Ternary BitNet GEMM Engine (Track U, Phase 311).
 * Weights in {-1, 0, +1} are packed 2 bits per weight (4 weights per byte):
 *   00_2 ->  0
 *   01_2 -> +1
 *   10_2 -> -1
 *   11_2 ->  0 (reserved/zero)
 *
 * Multiplication-free GEMM:
 *   Y = X * W = sum_{w=+1} X - sum_{w=-1} X
 */
class TernaryBitNet {
public:
    // Bit-packing utilities
    // Packs count ternary values in {-1, 0, 1} into packed 2-bit bytes (4 weights per byte)
    static std::shared_ptr<NDArray> pack_weights(const NDArray& unpacked_weights);
    static void pack_raw(const float* src, uint8_t* dst, size_t count);

    // Unpacks 2-bit packed bytes back to float values {-1.0f, 0.0f, 1.0f}
    static std::shared_ptr<NDArray> unpack_weights(const NDArray& packed_weights, const std::vector<int64_t>& original_shape);
    static void unpack_raw(const uint8_t* src, float* dst, size_t count);

    // Multiplication-free GEMM:
    // X: [M, K] Float32
    // W_packed: [N, (K + 3) / 4] (Row n contains K packed weights)
    // Output: [M, N] Float32 = (X @ W) * scale + bias
    static std::shared_ptr<NDArray> gemm(
        const NDArray& X,
        const NDArray& W_packed,
        int64_t K,
        int64_t N,
        float scale = 1.0f,
        std::shared_ptr<NDArray> bias = nullptr
    );

    // Direct CPU SIMD kernel (ARM NEON / Vectorized)
    static void gemm_cpu(
        const float* X,
        const uint8_t* W_packed,
        float* Y,
        int64_t M,
        int64_t K,
        int64_t N,
        float scale = 1.0f,
        const float* bias = nullptr
    );

    // Quantize arbitrary floating-point weights into 1.58-bit {-1, 0, +1} and pack:
    // gamma = mean(|W|), W_ternary = clip(round(W / gamma), -1, 1)
    static std::pair<std::shared_ptr<NDArray>, float> quantize_and_pack(const NDArray& float_weights);

    // Telemetry & stats
    static BitNetStats get_stats();
    static void reset_stats();

private:
    static BitNetStats stats_;
};

} // namespace kernels
} // namespace openkl
