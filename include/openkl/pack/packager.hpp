#pragma once

#include "openkl/core/types.hpp"
#include "openkl/compute/ndarray.hpp"
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>
#include <cstdint>

namespace openkl {
namespace pack {

enum class ActivationType {
    None,
    ReLU,
    GELU,
    Sigmoid,
    Tanh
};

struct LayerSpec {
    std::string name;
    int64_t in_features = 0;
    int64_t out_features = 0;
    ActivationType activation = ActivationType::None;
    bool has_bias = false;
    std::vector<float> weights; // Row-major [in_features, out_features]
    std::vector<float> bias;
};

struct ModelSpec {
    std::string model_name = "openkl_model";
    int64_t input_dim = 0;
    int64_t output_dim = 0;
    std::vector<LayerSpec> layers;

    void add_layer(const LayerSpec& layer) {
        layers.push_back(layer);
    }
};

class Packager {
public:
    Packager();
    ~Packager();

    // Generate self-contained minimal C++ runtime code
    static std::string generate_minimal_runtime_cpp(const ModelSpec& spec);

    // Compile self-contained C++ code to standalone stripped binary executable
    static bool compile_standalone(const std::string& cpp_source,
                                   const std::string& output_binary_path);

    // Export model directly to standalone binary
    static bool export_standalone(const ModelSpec& spec,
                                  const std::string& output_binary_path);

    // Query binary size
    static size_t get_binary_size_bytes(const std::string& binary_path);
};

} // namespace pack
} // namespace openkl
