#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include "openkl/compute/ndarray.hpp"

namespace openkl {
namespace quant {

// ============================================================================
// Phase 271: Activation-Aware Weight Quantization (AWQ)
// ============================================================================

struct AWQQuantResult {
    std::shared_ptr<NDArray> qweight;        // Packed quantized weights [K / pack_factor, M] or [M, K / pack_factor]
    std::shared_ptr<NDArray> scales;         // Per-group scales [K / group_size, M]
    std::shared_ptr<NDArray> zeros;          // Per-group zero-points [K / group_size, M]
    std::shared_ptr<NDArray> channel_scales; // Salient per-channel scale factors [K]
    int bits = 4;                            // 2, 3, 4, 8
    int group_size = 128;
    int in_features = 0;
    int out_features = 0;
};

// Profile activations to compute average channel magnitude:
// s_X[j] = (1 / B) * sum_{i=0}^{B-1} |X[i, j]|
// Identifies top 1% salient activation channels protecting weights from quantization distortion.
std::shared_ptr<NDArray> awq_profile_activations(const NDArray& X, float top_k_ratio = 0.01f);

// Compute optimal mathematical scale factors:
// s = clamp(s_X^alpha, min_scale, max_scale)
std::shared_ptr<NDArray> awq_compute_scale_factors(const NDArray& W,
                                                   const NDArray& s_X,
                                                   float alpha = 0.5f,
                                                   int group_size = 128);

// Protect salient weights and quantize into packed INT4/INT3/INT2 representations:
// 1. W' = W * diag(s)
// 2. Quantize W' into groups with scale and zero-point
// 3. Pack bits into contiguous memory buffer
AWQQuantResult awq_quantize(const NDArray& W,
                            const NDArray& channel_scales,
                            int bits = 4,
                            int group_size = 128);

// End-to-end AWQ quantization pipeline taking weight W [M, K] and calibration activations X [B, K]
AWQQuantResult awq_quantize_layer(const NDArray& W,
                                  const NDArray& X_calib,
                                  int bits = 4,
                                  int group_size = 128,
                                  float alpha = 0.5f);

} // namespace quant
} // namespace openkl
