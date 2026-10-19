#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include "openkl/compute/ndarray.hpp"

namespace openkl {
namespace quant {

// ============================================================================
// Phase 272: GPTQ Second-Order Optimal Brain Surgeon (OBS) Quantization
// ============================================================================

struct GPTQQuantResult {
    std::shared_ptr<NDArray> qweight;    // Packed quantized weights
    std::shared_ptr<NDArray> scales;     // Per-group scales
    std::shared_ptr<NDArray> zeros;      // Per-group zero points
    int bits = 4;
    int group_size = 128;
    int in_features = 0;
    int out_features = 0;
};

// Compute calibration Hessian matrix:
// H = (2 / B) * (X^T * X)
std::shared_ptr<NDArray> gptq_compute_hessian(const NDArray& X);

// Invert Hessian matrix with numerical diagonal damping:
// H_damped = H + damping * mean(diag(H)) * I
// H_inv = (H_damped)^{-1} via Cholesky decomposition
std::shared_ptr<NDArray> gptq_invert_hessian(const NDArray& H, float damping = 0.01f);

// GPTQ second-order optimal brain surgeon quantization:
// Iteratively quantizes weight columns and updates unquantized weights:
//   w_k -= (w_j - quant(w_j)) / H_inv[j, j] * H_inv[j, k]
GPTQQuantResult gptq_quantize(const NDArray& W,
                              const NDArray& H,
                              int bits = 4,
                              int group_size = 128,
                              float damping = 0.01f);

// End-to-end GPTQ layer quantization using calibration activations X [B, K]
GPTQQuantResult gptq_quantize_layer(const NDArray& W,
                                    const NDArray& X_calib,
                                    int bits = 4,
                                    int group_size = 128,
                                    float damping = 0.01f);

} // namespace quant
} // namespace openkl
