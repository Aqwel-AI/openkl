#include "openkl/edge/coreml_export.hpp"

#include <filesystem>
#include <fstream>
#include <sstream>
#include <cstring>

namespace openkl {
namespace edge {

namespace fs = std::filesystem;

CoreMLExporter::CoreMLExporter(CoreMLPackageConfig config)
    : config_(std::move(config)) {}

void CoreMLExporter::set_mil_program(const MILProgram& program) {
    mil_text_ = program.emit_mil_text();
}

void CoreMLExporter::set_mil_text(const std::string& mil_text) {
    mil_text_ = mil_text;
}

void CoreMLExporter::add_weight(const std::string& name,
                                const std::vector<int64_t>& shape,
                                DataType dtype,
                                const void* data,
                                size_t num_bytes) {
    RawWeight rw;
    rw.name = name;
    rw.shape = shape;
    rw.dtype = dtype;
    rw.bytes.resize(num_bytes);
    if (data && num_bytes > 0) {
        std::memcpy(rw.bytes.data(), data, num_bytes);
    }
    weights_.push_back(std::move(rw));
}

size_t CoreMLExporter::total_weight_bytes() const {
    size_t total = 0;
    for (const auto& w : weights_) {
        total += w.bytes.size();
    }
    return total;
}

std::string CoreMLExporter::generate_manifest_json() const {
    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"fileFormatVersion\": \"1.0.0\",\n";
    oss << "  \"itemInfoEntries\": {\n";
    oss << "    \"Data/com.apple.CoreML/model.mil\": {\n";
    oss << "      \"author\": \"" << config_.author << "\",\n";
    oss << "      \"description\": \"" << config_.description << "\",\n";
    oss << "      \"name\": \"model.mil\"\n";
    oss << "    }";

    if (!weights_.empty()) {
        oss << ",\n";
        oss << "    \"Data/com.apple.CoreML/weights/weight.bin\": {\n";
        oss << "      \"author\": \"" << config_.author << "\",\n";
        oss << "      \"description\": \"CoreML Aligned Binary Weights\",\n";
        oss << "      \"name\": \"weight.bin\"\n";
        oss << "    }\n";
    } else {
        oss << "\n";
    }

    oss << "  },\n";
    oss << "  \"rootModelInfo\": {\n";
    oss << "    \"author\": \"" << config_.author << "\",\n";
    oss << "    \"description\": \"" << config_.description << "\",\n";
    oss << "    \"version\": \"" << config_.version << "\",\n";
    oss << "    \"computeUnit\": \"" << config_.compute_unit << "\"\n";
    oss << "  }\n";
    oss << "}\n";
    return oss.str();
}

std::vector<uint8_t> CoreMLExporter::serialize_weights(std::vector<CoreMLWeightMetadata>& out_metadata) const {
    out_metadata.clear();
    std::vector<uint8_t> buffer;
    size_t alignment = config_.weight_alignment > 0 ? config_.weight_alignment : 64;

    for (const auto& w : weights_) {
        // Pad buffer to alignment
        size_t current_len = buffer.size();
        size_t remainder = current_len % alignment;
        if (remainder != 0) {
            size_t pad = alignment - remainder;
            buffer.insert(buffer.end(), pad, 0);
        }

        CoreMLWeightMetadata meta;
        meta.name = w.name;
        meta.shape = w.shape;
        meta.dtype = w.dtype;
        meta.offset = buffer.size();
        meta.size_bytes = w.bytes.size();

        buffer.insert(buffer.end(), w.bytes.begin(), w.bytes.end());
        out_metadata.push_back(meta);
    }

    weight_meta_cache_ = out_metadata;
    return buffer;
}

bool CoreMLExporter::export_package(const std::string& output_dir_path, std::string* error_msg) const {
    try {
        fs::path base_path(output_dir_path);
        if (base_path.extension() != ".mlpackage") {
            base_path += ".mlpackage";
        }

        fs::path data_path = base_path / "Data" / "com.apple.CoreML";
        fs::path weights_path = data_path / "weights";

        fs::create_directories(data_path);
        if (!weights_.empty()) {
            fs::create_directories(weights_path);
        }

        // 1. Write Manifest.json
        fs::path manifest_file = base_path / "Manifest.json";
        std::ofstream manifest_out(manifest_file, std::ios::out | std::ios::trunc);
        if (!manifest_out.is_open()) {
            if (error_msg) *error_msg = "Failed to open Manifest.json for writing: " + manifest_file.string();
            return false;
        }
        manifest_out << generate_manifest_json();
        manifest_out.close();

        // 2. Write model.mil
        fs::path mil_file = data_path / "model.mil";
        std::ofstream mil_out(mil_file, std::ios::out | std::ios::trunc);
        if (!mil_out.is_open()) {
            if (error_msg) *error_msg = "Failed to open model.mil for writing: " + mil_file.string();
            return false;
        }
        mil_out << mil_text_;
        mil_out.close();

        // 3. Write weights/weight.bin if weights exist
        if (!weights_.empty()) {
            std::vector<CoreMLWeightMetadata> metadata;
            std::vector<uint8_t> binary_weights = serialize_weights(metadata);

            fs::path bin_file = weights_path / "weight.bin";
            std::ofstream bin_out(bin_file, std::ios::out | std::ios::binary | std::ios::trunc);
            if (!bin_out.is_open()) {
                if (error_msg) *error_msg = "Failed to open weight.bin for writing: " + bin_file.string();
                return false;
            }
            if (!binary_weights.empty()) {
                bin_out.write(reinterpret_cast<const char*>(binary_weights.data()), binary_weights.size());
            }
            bin_out.close();
        }

        return true;
    } catch (const std::exception& e) {
        if (error_msg) *error_msg = std::string("Filesystem error during CoreML export: ") + e.what();
        return false;
    }
}

} // namespace edge
} // namespace openkl
