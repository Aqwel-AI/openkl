#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include "openkl/compute/ndarray.hpp"

namespace openkl {
namespace mamba {

struct MambaConfig {
    int64_t d_model = 64;
    int64_t d_state = 16;      // N
    int64_t d_conv = 4;        // K
    int64_t expand = 2;        // E -> d_inner = expand * d_model
    int64_t dt_rank = 4;       // rank for dt projection (e.g. ceil(d_model / 16))
    bool bias = false;
    bool conv_bias = true;
    double dt_min = 0.001;
    double dt_max = 0.1;
    double dt_init_floor = 1e-4;

    int64_t d_inner() const { return expand * d_model; }
};

struct MambaWeights {
    std::shared_ptr<NDArray> in_proj;      // [2 * d_inner, d_model]
    std::shared_ptr<NDArray> in_proj_bias; // [2 * d_inner] (optional)
    std::shared_ptr<NDArray> conv1d_weight;// [d_inner, 1, d_conv]
    std::shared_ptr<NDArray> conv1d_bias;  // [d_inner] (optional)
    std::shared_ptr<NDArray> x_proj;       // [dt_rank + 2 * d_state, d_inner]
    std::shared_ptr<NDArray> dt_proj;      // [d_inner, dt_rank]
    std::shared_ptr<NDArray> dt_proj_bias; // [d_inner]
    std::shared_ptr<NDArray> A_log;        // [d_inner, d_state] -> A = -exp(A_log)
    std::shared_ptr<NDArray> D;            // [d_inner]
    std::shared_ptr<NDArray> out_proj;     // [d_model, d_inner]
    std::shared_ptr<NDArray> out_proj_bias;// [d_model] (optional)
};

class MambaBlockState {
public:
    MambaBlockState(int64_t batch_size, int64_t d_inner, int64_t d_state, int64_t d_conv);
    void reset();

    int64_t batch_size;
    int64_t d_inner;
    int64_t d_state;
    int64_t d_conv;

    std::shared_ptr<NDArray> conv_state; // [B, d_inner, d_conv - 1]
    std::shared_ptr<NDArray> ssm_state;  // [B, d_inner, d_state]
};

// Phase 265: End-to-End Mamba Forward & Step Inference
// hidden_states: [B, L, d_model]
// Returns: [B, L, d_model]
std::shared_ptr<NDArray> mamba_forward(const NDArray& hidden_states,
                                       const MambaConfig& config,
                                       const MambaWeights& weights);

// token_state: [B, d_model]
// Returns: [B, d_model]
std::shared_ptr<NDArray> mamba_step(const NDArray& token_state,
                                    MambaBlockState& block_state,
                                    const MambaConfig& config,
                                    const MambaWeights& weights);

} // namespace mamba
} // namespace openkl
