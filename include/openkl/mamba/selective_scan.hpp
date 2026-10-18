#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include "openkl/compute/ndarray.hpp"

namespace openkl {
namespace mamba {

// Phase 263: Hardware-Fused Selective Scan Kernel (Mamba S6 Engine)
//
// Arguments:
// - u: input sequence [B, D, L]
// - delta: time-step scale [B, D, L]
// - A: diagonal state matrix [D, N]
// - B: input-dependent state matrix [B, N, L]
// - C: output-dependent state matrix [B, N, L]
// - D: optional direct feedthrough skip vector [D] (nullptr if none)
// - z: optional gating branch [B, D, L] for fused SiLU activation (nullptr if none)
// - delta_softplus: whether to apply softplus to delta before discretization
//
// Returns:
// - output: [B, D, L]
std::shared_ptr<NDArray> selective_scan(const NDArray& u,
                                        const NDArray& delta,
                                        const NDArray& A,
                                        const NDArray& B,
                                        const NDArray& C,
                                        const NDArray* D = nullptr,
                                        const NDArray* z = nullptr,
                                        bool delta_softplus = false);

// Single-step autoregressive decode kernel:
// Updates recurrent state [B, D, N] in-place with single token u_t [B, D]
// and returns output token y_t [B, D].
std::shared_ptr<NDArray> selective_state_update(NDArray& state,
                                                const NDArray& u_t,
                                                const NDArray& delta_t,
                                                const NDArray& A,
                                                const NDArray& B_t,
                                                const NDArray& C_t,
                                                const NDArray* D = nullptr,
                                                const NDArray* z_t = nullptr,
                                                bool delta_softplus = false);

} // namespace mamba
} // namespace openkl
