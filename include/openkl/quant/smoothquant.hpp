#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include "openkl/compute/ndarray.hpp"

namespace openkl {
namespace quant {

// ============================================================================
// Phase 273: SmoothQuant Activation-to-Weight Smoothing Migration
// ============================================================================

struct SmoothQuantResult {
    std::shared_ptr<NDArray> smoothed_W;     // Scaled weights: W' = diag(s) * W
    std::shared_ptr<NDArray> smoothing_scales; // Migration factors s_j
    std::shared_ptr<NDArray> W_int8;         // Quantized INT8 weights
    std::shared_ptr<NDArray> W_scales;       // Per-channel INT8 weight scales
};

// Compute SmoothQuant per-channel migration factors:
// s_j = (max |X_j|)^alpha / (max |W_j|)^(1 - alpha)
std::shared_ptr<NDArray> smoothquant_compute_scales(const NDArray& act_max,
                                                    const NDArray& weight_max,
                                                    float alpha = 0.5f);

// Apply SmoothQuant transformations to activations and weights:
// X' = X * diag(s)^{-1}
// W' = diag(s) * W
std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>>
smoothquant_transform(const NDArray& X,
                      const NDArray& W,
                      const NDArray& scales);

// Symmetric per-tensor INT8 quantization for activations:
// X_int8 = clamp(round(X / scale), -128, 127)
std::pair<std::shared_ptr<NDArray>, float>
quantize_int8_per_tensor(const NDArray& X);

// Symmetric per-channel INT8 quantization for weights:
// W_int8 = clamp(round(W / scale_j), -128, 127)
std::pair<std::shared_ptr<NDArray>, std::shared_ptr<NDArray>>
quantize_int8_per_channel(const NDArray& W);

// Hardware-accelerated W8A8 GEMM:
// Computes C = (X_int8 * W_int8^T) * (x_scale * w_scales^T) + bias
std::shared_ptr<NDArray> w8a8_gemm(const NDArray& X_int8,
                                   const NDArray& W_int8,
                                   float x_scale,
                                   const NDArray& w_scales,
                                   const NDArray* bias = nullptr);

} // namespace quant
} // namespace openkl
