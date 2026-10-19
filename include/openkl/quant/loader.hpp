#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include "openkl/compute/ndarray.hpp"
#include "openkl/quant/awq.hpp"
#include "openkl/quant/gptq.hpp"
#include "openkl/quant/smoothquant.hpp"
#include "openkl/quant/gemv.hpp"

namespace openkl {
namespace quant {

// ============================================================================
// Phase 275: Quantized Serving Engine & Weight Format Loader
// ============================================================================

enum class QuantMethod {
    AWQ,
    GPTQ,
    SmoothQuant,
    GGUF
};

QuantMethod parse_quant_method(const std::string& name);
std::string quant_method_to_string(QuantMethod method);

struct QuantizedLinearWeights {
    std::shared_ptr<NDArray> qweight;    // Packed low-bit weight matrix
    std::shared_ptr<NDArray> scales;     // Per-group or per-channel scales
    std::shared_ptr<NDArray> zeros;      // Per-group zero points (optional)
    std::shared_ptr<NDArray> bias;       // Additive bias (optional)
    int in_features = 0;
    int out_features = 0;
    int bits = 4;
    int group_size = 128;
    QuantMethod method = QuantMethod::AWQ;
};

// Mixed-precision linear forward pass:
// Automatically selects fused GEMV micro-kernel for single-token autoregressive generation (B=1),
// or tiled low-bit GEMM for batched prompt prefill (B > 1).
std::shared_ptr<NDArray> quantized_linear_forward(const NDArray& x,
                                                 const QuantizedLinearWeights& weights);

// Serialized quantized checkpoint container holding named quantized layers
class QuantizedModelArchive {
public:
    void add_layer(const std::string& name, const QuantizedLinearWeights& layer);
    const QuantizedLinearWeights& get_layer(const std::string& name) const;
    bool has_layer(const std::string& name) const;
    std::vector<std::string> layer_names() const;
    size_t num_layers() const { return layers_.size(); }

private:
    std::unordered_map<std::string, QuantizedLinearWeights> layers_;
};

} // namespace quant
} // namespace openkl
