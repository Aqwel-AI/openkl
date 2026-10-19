#pragma once

#include "openkl/core/types.hpp"
#include "openkl/edge/mil_gen.hpp"

#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>

namespace openkl {
namespace edge {

struct CoreMLWeightMetadata {
    std::string name;
    std::vector<int64_t> shape;
    DataType dtype{DataType::Float32};
    uint64_t offset{0};
    uint64_t size_bytes{0};
};

struct CoreMLPackageConfig {
    std::string model_name{"openkl_model"};
    std::string author{"OpenKL"};
    std::string description{"OpenKL High-Performance Compiled CoreML Package"};
    std::string version{"1.0.0"};
    std::string compute_unit{"all"}; // "all", "cpuAndGPU", "cpuOnly", "cpuAndANE"
    size_t weight_alignment{64};     // 64-byte alignment required by Apple mmap
};

class CoreMLExporter {
public:
    explicit CoreMLExporter(CoreMLPackageConfig config = CoreMLPackageConfig());
    ~CoreMLExporter() = default;

    // Set configuration
    void set_config(const CoreMLPackageConfig& config) { config_ = config; }
    const CoreMLPackageConfig& config() const { return config_; }

    // Set MIL program / text
    void set_mil_program(const MILProgram& program);
    void set_mil_text(const std::string& mil_text);
    const std::string& mil_text() const { return mil_text_; }

    // Register weights
    void add_weight(const std::string& name,
                    const std::vector<int64_t>& shape,
                    DataType dtype,
                    const void* data,
                    size_t num_bytes);

    // Serialization helpers
    std::string generate_manifest_json() const;
    std::vector<uint8_t> serialize_weights(std::vector<CoreMLWeightMetadata>& out_metadata) const;

    // Export complete .mlpackage directory bundle
    bool export_package(const std::string& output_dir_path, std::string* error_msg = nullptr) const;

    size_t total_weight_bytes() const;
    size_t num_weights() const { return weights_.size(); }
    const std::vector<CoreMLWeightMetadata>& get_weight_metadata() const { return weight_meta_cache_; }

private:
    struct RawWeight {
        std::string name;
        std::vector<int64_t> shape;
        DataType dtype;
        std::vector<uint8_t> bytes;
    };

    CoreMLPackageConfig config_;
    std::string mil_text_;
    std::vector<RawWeight> weights_;
    mutable std::vector<CoreMLWeightMetadata> weight_meta_cache_;
};

} // namespace edge
} // namespace openkl
