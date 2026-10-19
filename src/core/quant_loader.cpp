#include "openkl/quant/loader.hpp"
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <algorithm>

namespace openkl {
namespace quant {

QuantMethod parse_quant_method(const std::string& name) {
    std::string n = name;
    std::transform(n.begin(), n.end(), n.begin(), ::tolower);
    if (n == "awq") return QuantMethod::AWQ;
    if (n == "gptq") return QuantMethod::GPTQ;
    if (n == "smoothquant" || n == "sq") return QuantMethod::SmoothQuant;
    if (n == "gguf") return QuantMethod::GGUF;
    throw std::invalid_argument("Unknown QuantMethod: " + name + " (expected awq, gptq, smoothquant, gguf)");
}

std::string quant_method_to_string(QuantMethod method) {
    switch (method) {
        case QuantMethod::AWQ: return "awq";
        case QuantMethod::GPTQ: return "gptq";
        case QuantMethod::SmoothQuant: return "smoothquant";
        case QuantMethod::GGUF: return "gguf";
    }
    return "unknown";
}

std::shared_ptr<NDArray> quantized_linear_forward(const NDArray& x,
                                                 const QuantizedLinearWeights& weights) {
    if (!weights.qweight || !weights.scales) {
        throw std::invalid_argument("quantized_linear_forward: weights must contain qweight and scales");
    }

    // Check dimensions
    int64_t K = weights.in_features;
    int64_t M = weights.out_features;

    if (x.ndim() == 1 || (x.ndim() == 2 && x.shape()[0] == 1)) {
        // Fast path: Autoregressive single-token GEMV micro-kernel
        auto y_vec = gemv_lowbit(
            x,
            *weights.qweight,
            *weights.scales,
            weights.zeros.get(),
            weights.bits,
            weights.group_size,
            weights.bias.get()
        );
        if (x.ndim() == 2) {
            // Reshape [M] -> [1, M]
            return y_vec->reshape({1, M});
        }
        return y_vec;
    } else if (x.ndim() == 2) {
        // Batched prompt prefill: [B, K] -> [B, M]
        int64_t B = x.shape()[0];
        auto Y = NDArray::create({B, M}, DataType::Float32);
        float* y_ptr = static_cast<float*>(Y->raw_data());

        const float* x_data = static_cast<const float*>(x.raw_data());
        for (int64_t b = 0; b < B; ++b) {
            auto x_row = NDArray::create({K}, DataType::Float32);
            std::memcpy(x_row->raw_data(), x_data + b * K, K * sizeof(float));
            auto y_row = gemv_lowbit(
                *x_row,
                *weights.qweight,
                *weights.scales,
                weights.zeros.get(),
                weights.bits,
                weights.group_size,
                weights.bias.get()
            );
            const float* row_ptr = static_cast<const float*>(y_row->raw_data());
            std::memcpy(y_ptr + b * M, row_ptr, M * sizeof(float));
        }
        return Y;
    } else if (x.ndim() == 3) {
        // 3D input: [B, L, K] -> [B, L, M]
        int64_t B = x.shape()[0];
        int64_t L = x.shape()[1];
        int64_t total_tokens = B * L;
        auto x_flat = x.reshape({total_tokens, K});
        auto y_flat = quantized_linear_forward(*x_flat, weights);
        return y_flat->reshape({B, L, M});
    }

    throw std::invalid_argument("quantized_linear_forward: x must have 1, 2, or 3 dimensions");
}

void QuantizedModelArchive::add_layer(const std::string& name, const QuantizedLinearWeights& layer) {
    layers_[name] = layer;
}

const QuantizedLinearWeights& QuantizedModelArchive::get_layer(const std::string& name) const {
    auto it = layers_.find(name);
    if (it == layers_.end()) {
        throw std::out_of_range("Layer not found in QuantizedModelArchive: " + name);
    }
    return it->second;
}

bool QuantizedModelArchive::has_layer(const std::string& name) const {
    return layers_.find(name) != layers_.end();
}

std::vector<std::string> QuantizedModelArchive::layer_names() const {
    std::vector<std::string> names;
    names.reserve(layers_.size());
    for (const auto& pair : layers_) {
        names.push_back(pair.first);
    }
    return names;
}

} // namespace quant
} // namespace openkl
