#pragma once

#include "openkl/core/types.hpp"
#include "openkl/compute/ndarray.hpp"
#include <string>
#include <vector>
#include <unordered_map>
#include <memory>
#include <variant>

namespace openkl {
namespace io {

enum class ModelFileFormat {
    Unknown,
    GGUF_v1,
    GGUF_v2,
    GGUF_v3,
    Safetensors
};

struct TensorMeta {
    std::string name;
    std::vector<int64_t> shape;
    DataType dtype = DataType::Float32;
    size_t byte_offset = 0;       // Absolute file offset to tensor payload
    size_t size_in_bytes = 0;
};

using MetadataValue = std::variant<
    int64_t,
    uint64_t,
    double,
    float,
    bool,
    std::string,
    std::vector<std::string>,
    std::vector<int64_t>,
    std::vector<double>
>;

class FastModelLoader {
public:
    FastModelLoader();
    ~FastModelLoader();

    FastModelLoader(const FastModelLoader&) = delete;
    FastModelLoader& operator=(const FastModelLoader&) = delete;
    FastModelLoader(FastModelLoader&& other) noexcept;
    FastModelLoader& operator=(FastModelLoader&& other) noexcept;

    // Load file with zero-copy mmap
    bool open(const std::string& filepath);
    void close();

    // Query file status and format
    bool is_open() const { return fd_ >= 0 && mmap_ptr_ != nullptr; }
    ModelFileFormat format() const { return format_; }
    std::string format_string() const;
    const std::string& filepath() const { return filepath_; }
    size_t file_size() const { return file_size_; }

    // Tensor queries
    size_t tensor_count() const { return tensor_names_.size(); }
    const std::vector<std::string>& tensor_names() const { return tensor_names_; }
    bool has_tensor(const std::string& name) const;
    TensorMeta get_tensor_meta(const std::string& name) const;

    // Aligned views retain the mapping. Unaligned tensors use owned storage.
    std::shared_ptr<NDArray> get_tensor(const std::string& name, DeviceType device = DeviceType::CPU) const;

    // Metadata dictionary
    const std::unordered_map<std::string, MetadataValue>& metadata() const { return metadata_; }
    bool has_metadata(const std::string& key) const;
    MetadataValue get_metadata(const std::string& key) const;

    // Static loaders
    static std::shared_ptr<FastModelLoader> load(const std::string& filepath);
    static std::shared_ptr<FastModelLoader> load_gguf(const std::string& filepath);
    static std::shared_ptr<FastModelLoader> load_safetensors(const std::string& filepath);

    // Helpers to create synthetic GGUF (v1, v2, v3) and Safetensors files
    static bool save_dummy_gguf(const std::string& filepath,
                                uint32_t version,
                                const std::unordered_map<std::string, std::shared_ptr<NDArray>>& tensors,
                                const std::unordered_map<std::string, std::string>& metadata = {});

    static bool save_dummy_safetensors(const std::string& filepath,
                                       const std::unordered_map<std::string, std::shared_ptr<NDArray>>& tensors,
                                       const std::unordered_map<std::string, std::string>& metadata = {});

private:
    bool parse_gguf();
    bool parse_safetensors();

    std::string filepath_;
    int fd_ = -1;
    std::shared_ptr<void> mmap_ptr_;
    size_t file_size_ = 0;
    ModelFileFormat format_ = ModelFileFormat::Unknown;

    std::unordered_map<std::string, TensorMeta> tensors_;
    std::vector<std::string> tensor_names_;
    std::unordered_map<std::string, MetadataValue> metadata_;
};

} // namespace io
} // namespace openkl
