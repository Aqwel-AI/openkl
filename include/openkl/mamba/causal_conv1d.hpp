#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include "openkl/compute/ndarray.hpp"

namespace openkl {
namespace mamba {

// Phase 264: 1D Causal Depthwise Convolution with Activation & State Retention
//
// Sequence forward pass:
// - input: [B, D, L]
// - weight: depthwise 1D filter [D, 1, K] or [D, K]
// - bias: optional bias [D] (nullptr if none)
// - activation: "silu", "gelu", or "none"
// Returns: [B, D, L] with strict causal padding (K-1 past tokens)
std::shared_ptr<NDArray> causal_conv1d(const NDArray& input,
                                       const NDArray& weight,
                                       const NDArray* bias = nullptr,
                                       const std::string& activation = "silu");

// Single-step autoregressive decode pass:
// - x_t: current token [B, D]
// - conv_state: buffer [B, D, K - 1] updated in-place with current token
// - weight: [D, 1, K] or [D, K]
// - bias: optional bias [D]
// - activation: "silu", "gelu", or "none"
// Returns: output token [B, D]
std::shared_ptr<NDArray> causal_conv1d_update(const NDArray& x_t,
                                              NDArray& conv_state,
                                              const NDArray& weight,
                                              const NDArray* bias = nullptr,
                                              const std::string& activation = "silu");

} // namespace mamba
} // namespace openkl
