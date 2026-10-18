#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include "openkl/compute/ndarray.hpp"

namespace openkl {
namespace mamba {

enum class DiscretizeMethod {
    ZOH = 0,      // Zero-Order Hold: exp(delta * A)
    Bilinear,     // Tustin / Bilinear transform: (I - delta/2 * A)^(-1) * (I + delta/2 * A)
    Euler         // First-order forward Euler: I + delta * A
};

// Phase 262: State-Space Discretization
// Computes discrete A_bar given delta and diagonal continuous A:
// A_bar = exp(delta * A)
// delta shape: [B, D, L] or [D] or [B, D]
// A shape: [D, N] (typically negative continuous values)
// Returns A_bar: [B, D, L, N] or [B, D, N]
std::shared_ptr<NDArray> discretize_A(const NDArray& delta,
                                      const NDArray& A,
                                      DiscretizeMethod method = DiscretizeMethod::ZOH);

// Computes discrete B_bar given delta, continuous A, and B:
// Under ZOH with diagonal A:
// B_bar = (exp(delta * A) - I) / A * B  (or delta * B if A is close to 0)
// delta shape: [B, D, L], A shape: [D, N], B shape: [B, N, L]
// Returns B_bar: [B, D, L, N]
std::shared_ptr<NDArray> discretize_B(const NDArray& delta,
                                      const NDArray& A,
                                      const NDArray& B);

} // namespace mamba
} // namespace openkl
